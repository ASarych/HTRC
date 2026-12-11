#include "prefill_bridge.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace htrc_bridge {
namespace {
using namespace htrc_attn;
constexpr int budget=2051;
constexpr int max_prefix=32768;
constexpr size_t mib=1024ull*1024;
__global__ void choose_anchors(const float* q,float* a){
    int h=blockIdx.x,d=threadIdx.x;
    a[h*D+d]=q[h*G*D+d]/16.f;
}
// Gather only newly closed leaves from the native page layout. The caller
// guarantees page/host alias stability and stream ordering until completion.
__global__ void gather(Pages p,int first,int count,__half* k,__half* v,int* status){
    int t=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    if(t>=count)return;
    int logical=first+t,lp=logical/p.page_size;
    int phys=lp<p.logical_pages?p.table[lp]:-1;
    if(phys<0||phys>=p.physical_pages){
        if(d==0&&h==0)atomicExch(status,1);
        return;
    }
    size_t src=(((size_t)phys*H+h)*p.page_size+logical%p.page_size)*D+d;
    size_t dst=((size_t)t*H+h)*D+d;
    k[dst]=p.k[src];v[dst]=p.v[src];
}
}
Prefill::~Prefill(){
    if(scores_)cudaFree(scores_);if(anchors_)cudaFree(anchors_);
    if(result_)cudaFree(result_);if(picked_)cudaFree(picked_);
    if(status_)cudaFree(status_);if(k_)cudaFree(k_);if(v_)cudaFree(v_);
}
bool Prefill::sync(cudaError_t e,const char* context,std::string& err){
    if(e==cudaSuccess)e=cudaStreamSynchronize(stream_);
    if(e==cudaSuccess)return true;
    err=std::string("HTRC ")+context+": "+cudaGetErrorString(e);return false;
}
bool Prefill::init(int cap,const float* q,cudaStream_t stream,std::string& err){
    stream_=stream;capacity_=cap;batch_=std::min(16,(cap+L-1)/L);
    auto alloc=[&](auto** p,size_t n,const char* label){
        auto e=cudaMalloc(p,n*sizeof(**p));
        if(e==cudaSuccess)return true;
        err=std::string("HTRC allocate ")+label+": "+cudaGetErrorString(e);return false;
    };
    if(!alloc(&scores_,cap/4+1,"scores")||!alloc(&anchors_,H*D,"anchors")||
       !alloc(&result_,Q*D,"result")||!alloc(&picked_,budget,"ids")||
       !alloc(&status_,1,"status")||!alloc(&k_,(size_t)batch_*L*H*D,"K scratch")||
       !alloc(&v_,(size_t)batch_*L*H*D,"V scratch"))return false;
    choose_anchors<<<H,D,0,stream_>>>(q,anchors_);
    if(!sync(cudaPeekAtLastError(),"anchors",err))return false;
    if(!sync(index_.init(std::max(1,cap/4),64*mib,stream_),"index init",err)||
       !sync(forest_.init(cap,batch_,64*mib,anchors_,stream_),"forest init",err))return false;
    ready_=true;return true;
}
bool Prefill::extend(const Pages& p,int tokens,std::string& err){
    int target=tokens/L;
    while(forest_.closed_leaves()<target){
        int first=forest_.closed_leaves(),count=std::min(batch_,target-first);
        auto e=cudaMemsetAsync(status_,0,sizeof(int),stream_);
        if(e!=cudaSuccess)return sync(e,"clear gather status",err);
        gather<<<dim3(count*L,H),D,0,stream_>>>(p,first*L,count*L,k_,v_,status_);
        e=cudaPeekAtLastError();if(e!=cudaSuccess)return sync(e,"paged gather launch",err);
        int status=0;
        if(!sync(cudaMemcpyAsync(&status,status_,sizeof(int),cudaMemcpyDeviceToHost,stream_),"paged gather",err))return false;
        if(status){err="HTRC newly closed leaf has an absent KV page";return false;}
        if(!sync(forest_.append(k_,v_,first,count),"append summaries",err))return false;
    }
    return true;
}
bool Prefill::evaluate(const Pages& p,const float* q,int tokens,int width,
                       float lam,float rho,std::string& err){
    if(!sync(forest_.plan(q,picked_,width,tokens,lam,rho),"far plan",err))return false;
    for(int first=0;first<forest_.planned_leaves();){
        int count=std::min(batch_,forest_.planned_leaves()-first);
        if(!sync(forest_.exact(p,first,count),"paged exact",err))return false;
        first+=count;
    }
    return sync(forest_.finish(result_),"far finish",err);
}
bool Prefill::row(int capacity,int start,int tokens,const strata::kernels::QsaShapes& s,
                   const float* pooled,const float* dead,const float* iq,
                   const float* q,const int32_t* native_ids,const int32_t* step,
                   const Pages& p,float* native_output,bool replace,float lam,float rho,
                   cudaStream_t stream,std::string& err){
    cudaStreamCaptureStatus capture;
    if(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess||capture!=cudaStreamCaptureStatusNone){
        err="HTRC cannot run inside CUDA Graph capture";return false;
    }
    if(capacity<1||capacity>max_prefix||start!=seen_||tokens<=start||tokens>capacity||
       (ready_&&(capacity!=capacity_||stream!=stream_))||
       s.n_head!=Q||s.n_head_kv!=H||s.head_dim!=D||s.idx_n_head!=4||s.idx_dim!=128||
       s.idx_block!=4||s.idx_top_k!=2048||s.page_size!=4||p.page_size!=4||
       p.logical_pages<(tokens+3)/4||p.physical_pages<1||!p.k||!p.v||!p.table||
       !pooled||!dead||!iq||!q||!native_ids||!step||!native_output||
       !std::isfinite(lam)||lam<0||!std::isfinite(rho)||rho<0||
       (replace&&(tokens!=capacity||tokens<=budget||lam<=0))){
        err="HTRC unsupported geometry, prefix, page state or replacement settings";return false;
    }
    if(!ready_&&!init(capacity,q,stream,err))return false;
    int32_t hs[4];
    if(!sync(cudaMemcpyAsync(hs,step,sizeof(hs),cudaMemcpyDeviceToHost,stream_),"step",err))return false;
    int width=std::min(tokens,budget),groups=tokens/4;
    if(hs[0]!=tokens-1||hs[1]!=tokens||hs[2]!=groups||hs[3]!=width){
        err="HTRC native step metadata mismatch";return false;
    }
    if(!sync(index_.update(pooled,groups),"index update",err)||
       !sync(index_.score(iq,dead,tokens,width,scores_,capacity_/4+1),"index score",err))return false;
    strata::kernels::qsa_block_topk(scores_,step,1,capacity_/4+1,budget,s,picked_,stream_,groups+1);
    if(!sync(cudaPeekAtLastError(),"native topk",err))return false;
    std::vector<int32_t> expected(width),actual(width);
    if(!sync(cudaMemcpyAsync(expected.data(),native_ids,width*sizeof(int32_t),cudaMemcpyDeviceToHost,stream_),"native ids",err)||
       !sync(cudaMemcpyAsync(actual.data(),picked_,width*sizeof(int32_t),cudaMemcpyDeviceToHost,stream_),"tree ids",err))return false;
    if(expected!=actual){err="HTRC native selected-cell mismatch at prefix "+std::to_string(tokens);return false;}
    if(!extend(p,tokens,err)||!evaluate(p,q,tokens,width,0.f,rho,err))return false;
    std::vector<float> ref(Q*D),got(Q*D);
    if(!sync(cudaMemcpyAsync(ref.data(),native_output,ref.size()*sizeof(float),cudaMemcpyDeviceToHost,stream_),"native output",err)||
       !sync(cudaMemcpyAsync(got.data(),result_,got.size()*sizeof(float),cudaMemcpyDeviceToHost,stream_),"exact output",err))return false;
    double squared=0,norm=0;
    for(size_t i=0;i<ref.size();++i){
        if(!std::isfinite(ref[i])||!std::isfinite(got[i])){err="HTRC nonfinite output";return false;}
        double d=(double)got[i]-ref[i];squared+=d*d;norm+=(double)ref[i]*ref[i];
    }
    double rel=std::sqrt(squared/std::max(norm,1e-20));
    if(rel>0.02){err="HTRC lambda=0 attention parity failed at prefix "+std::to_string(tokens)+", relative L2 "+std::to_string(rel);return false;}
    std::fprintf(stderr,"HTRC native prefill: prefix=%d selected-cell parity=PASS exact_relL2=%.9g summaries=%d source_pages=%d\n",
                 tokens,rel,forest_.closed_leaves(),p.physical_pages);
    if(replace){
        if(!evaluate(p,q,tokens,width,lam,rho,err))return false;
        if(!sync(cudaMemcpyAsync(native_output,result_,Q*D*sizeof(float),cudaMemcpyDeviceToDevice,stream_),"replace final row",err))return false;
        std::fprintf(stderr,"HTRC native prefill: final row replaced, lambda=%.9g rho=%.9g\n",lam,rho);
    }
    seen_=tokens;return true;
}
}
