#include "graph_dma_transport.cuh"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace htrc_dma;
static void ck(cudaError_t e){if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}}
__global__ void make_next(int32_t* r,const int32_t* pos){
    r[0]=*pos;r[1]=4;
    r[2]=0;r[3]=1;r[4]=4;r[5]=*pos==45?63:9;
}
static void test_format(const std::vector<size_t>& strides){
    constexpr int cap=64,budget=4;
    size_t total=0;for(auto s:strides)total+=s*cap;
    uint8_t *cpu=nullptr,*mapped=nullptr;
    ck(cudaHostAlloc(reinterpret_cast<void**>(&cpu),total,cudaHostAllocMapped));
    ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped),cpu,0));
    for(size_t i=0;i<total;++i)cpu[i]=uint8_t((i*71+i/19)%251);
    Plane planes[4]{};uint8_t* seen[4]{};size_t off=0;
    for(size_t i=0;i<strides.size();++i){
        auto s=strides[i];planes[i].mapped=mapped+off;planes[i].stride=s;
        ck(cudaMalloc(reinterpret_cast<void**>(&planes[i].stage),s*budget));
        ck(cudaHostAlloc(reinterpret_cast<void**>(&seen[i]),s*budget,cudaHostAllocDefault));
        off+=s*cap;
    }
    int32_t *pos=nullptr,*hp=nullptr,*rec=nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&pos),sizeof(int32_t)));
    ck(cudaHostAlloc(reinterpret_cast<void**>(&hp),sizeof(int32_t),cudaHostAllocDefault));
    ck(cudaHostAlloc(reinterpret_cast<void**>(&rec),6*sizeof(int32_t),cudaHostAllocDefault));
    cudaStream_t s=nullptr;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    {
        GraphDmaStage d;ck(d.init(cpu,mapped,total,planes,int(strides.size()),cap,budget));
        cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
        ck(d.wait(s));
        ck(cudaMemcpyAsync(rec,d.record(),6*sizeof(int32_t),cudaMemcpyDeviceToHost,s));
        for(size_t i=0;i<strides.size();++i)
            ck(cudaMemcpyAsync(seen[i],planes[i].stage,strides[i]*budget,cudaMemcpyDeviceToHost,s));
        make_next<<<1,1,0,s>>>(d.record(),pos);ck(cudaPeekAtLastError());
        ck(d.export_record(s));
        ck(cudaStreamEndCapture(s,&graph));ck(cudaGraphInstantiate(&exec,graph,0));
        int prev=-1;
        for(int p:{40,41,42,44,45,46,47}){
            ck(d.prepare(p,s));*hp=p;
            ck(cudaMemcpyAsync(pos,hp,sizeof(int32_t),cudaMemcpyHostToDevice,s));
            ck(cudaGraphLaunch(exec,s));ck(cudaStreamSynchronize(s));
            bool hit=prev==p-1&&prev!=45;
            assert(rec[0]==p&&rec[1]==(hit?4:0));
            if(hit){
                const int ids[]={0,1,4,9};off=0;
                for(size_t i=0;i<strides.size();++i){
                    size_t n=strides[i];
                    for(int j=0;j<4;++j)assert(std::memcmp(seen[i]+j*n,cpu+off+ids[j]*n,n)==0);
                    off+=n*cap;
                }
            }
            prev=p;
        }
        auto stats=d.stats();assert(stats.calls==7&&stats.pages==16&&stats.runs==12);
        ck(cudaGraphExecDestroy(exec));ck(cudaGraphDestroy(graph));
    }
    ck(cudaStreamDestroy(s));ck(cudaFree(pos));ck(cudaFreeHost(hp));ck(cudaFreeHost(rec));
    for(size_t i=0;i<strides.size();++i){ck(cudaFree(planes[i].stage));ck(cudaFreeHost(seen[i]));}
    ck(cudaFreeHost(cpu));
}
int main(){
    ck(cudaSetDeviceFlags(cudaDeviceMapHost));
    test_format({4096,4096});test_format({2048,2048,64,64});
    test_format({1152,1152});test_format({2048,64,1152});
    std::puts("PASS: pinned DMA, external event graph replay, four page layouts and stale/malformed fallback");
}
