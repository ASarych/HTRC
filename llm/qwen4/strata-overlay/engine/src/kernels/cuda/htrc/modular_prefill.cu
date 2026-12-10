#include "modular_prefill.hpp"
#include "qsa_index.cuh"
#include "strata/kernels/qsa_select.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace htrc_modular {
namespace {
using namespace htrc_attn;
constexpr int budget=2051,max_prefix=32768;
constexpr size_t mib=1024ull*1024;
bool sync(cudaStream_t s,cudaError_t e,const char* label,std::string& error){
    if(e==cudaSuccess)e=cudaStreamSynchronize(s);
    if(e==cudaSuccess)return true;
    error=std::string("attention ")+label+": "+cudaGetErrorString(e);return false;
}
template<class T> bool allocate(T** p,size_t n,const char* label,std::string& error){
    auto e=cudaMalloc(p,n*sizeof(T));
    if(e==cudaSuccess)return true;
    error=std::string("attention allocate ")+label+": "+cudaGetErrorString(e);return false;
}
class NativeSelector final:public Selector {
public:
    bool select(const Row& r,const int32_t*& ids,std::string&)override{
        ids=r.native_ids;return true;
    }
};
class TreeSelector final:public Selector {
    htrc_qsa::Index index_;
    float* scores_=nullptr;
    int32_t* picked_=nullptr;
    bool ready_=false;
public:
    ~TreeSelector()override{if(scores_)cudaFree(scores_);if(picked_)cudaFree(picked_);}
    bool select(const Row& r,const int32_t*& ids,std::string& error)override{
        int groups=r.tokens/4,stride=r.capacity/4+1;
        if(!ready_){
            if(!allocate(&scores_,stride,"index scores",error)||!allocate(&picked_,budget,"index ids",error)||
               !sync(r.stream,index_.init(std::max(1,r.capacity/4),64*mib,r.stream),"index init",error))return false;
            ready_=true;
        }
        if(!sync(r.stream,index_.update(r.pooled,groups),"index update",error)||
           !sync(r.stream,index_.score(r.index_q,r.dead,r.tokens,r.width,scores_,stride),"index score",error))return false;
        strata::kernels::qsa_block_topk(scores_,r.step,1,stride,budget,r.shape,picked_,r.stream,groups+1);
        if(!sync(r.stream,cudaPeekAtLastError(),"native topk",error))return false;
        std::vector<int32_t> native(r.width),got(r.width);
        if(!sync(r.stream,cudaMemcpyAsync(native.data(),r.native_ids,r.width*sizeof(int32_t),cudaMemcpyDeviceToHost,r.stream),"native ids",error)||
           !sync(r.stream,cudaMemcpyAsync(got.data(),picked_,r.width*sizeof(int32_t),cudaMemcpyDeviceToHost,r.stream),"tree ids",error))return false;
        if(native!=got){error="attention tree selected-cell mismatch at prefix "+std::to_string(r.tokens);return false;}
        ids=picked_;
        std::fprintf(stderr,"attention selector=tree prefix=%d selected-cell parity=PASS\n",r.tokens);
        return true;
    }
};
class NativeOperator final:public Operator {
public:
    bool observe(const Row&,const int32_t*,const htrc_modules::Plan&,bool replace,
                 const float*& result,std::string& error)override{
        result=nullptr;
        if(replace){error="native operator does not replace output";return false;}
        return true;
    }
};
__global__ void anchors(const float* q,float* a,bool zero){
    int h=blockIdx.x,d=threadIdx.x;a[h*D+d]=zero?0.f:q[h*G*D+d]/16.f;
}
__global__ void gather(Pages p,int first,int count,__half* k,__half* v,int* status){
    int t=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    if(t>=count)return;
    int logical=first+t,lp=logical/p.page_size;
    int phys=lp<p.logical_pages?p.table[lp]:-1;
    if(phys<0||phys>=p.physical_pages){if(d==0&&h==0)atomicExch(status,1);return;}
    size_t src=(((size_t)phys*H+h)*p.page_size+logical%p.page_size)*D+d;
    size_t dst=((size_t)t*H+h)*D+d;
    k[dst]=p.k[src];v[dst]=p.v[src];
}
// Shared first-order implementation. Different mathematical operators choose
// their own anchor rule and exactness. It is not a full published Multipole
// implementation: zero anchor is a controlled untrained first-order baseline.
class ForestOperator:public Operator {
    Forest forest_;
    float *anchors_=nullptr,*out_=nullptr;
    int* status_=nullptr;
    __half *k_=nullptr,*v_=nullptr;
    int batch_=0;
    bool ready_=false;
    const bool zero_,force_;
    bool init(const Row& r,std::string& error){
        batch_=std::min(16,(r.capacity+L-1)/L);
        if(!allocate(&anchors_,H*D,"anchors",error)||!allocate(&out_,Q*D,"output",error)||
           !allocate(&status_,1,"status",error)||!allocate(&k_,(size_t)batch_*L*H*D,"K scratch",error)||
           !allocate(&v_,(size_t)batch_*L*H*D,"V scratch",error))return false;
        anchors<<<H,D,0,r.stream>>>(r.q,anchors_,zero_);
        if(!sync(r.stream,cudaPeekAtLastError(),"anchors",error)||
           !sync(r.stream,forest_.init(r.capacity,batch_,64*mib,anchors_,r.stream),"forest init",error))return false;
        ready_=true;return true;
    }
    bool extend(const Row& r,std::string& error){
        while(forest_.closed_leaves()<r.tokens/L){
            int first=forest_.closed_leaves(),count=std::min(batch_,r.tokens/L-first);
            auto e=cudaMemsetAsync(status_,0,sizeof(int),r.stream);
            if(e!=cudaSuccess)return sync(r.stream,e,"clear gather status",error);
            gather<<<dim3(count*L,H),D,0,r.stream>>>(r.pages,first*L,count*L,k_,v_,status_);
            if((e=cudaPeekAtLastError())!=cudaSuccess)return sync(r.stream,e,"gather launch",error);
            int status=0;
            if(!sync(r.stream,cudaMemcpyAsync(&status,status_,sizeof(int),cudaMemcpyDeviceToHost,r.stream),"gather",error))return false;
            if(status){error="attention missing native KV page";return false;}
            if(!sync(r.stream,forest_.append(k_,v_,first,count),"append",error))return false;
        }
        return true;
    }
    bool evaluate(const Row& r,const int32_t* ids,float lambda,float rho,bool force,std::string& error){
        if(!sync(r.stream,forest_.plan(r.q,ids,r.width,r.tokens,lambda,rho,force),"plan",error))return false;
        for(int first=0;first<forest_.planned_leaves();){
            int count=std::min(batch_,forest_.planned_leaves()-first);
            if(!sync(r.stream,forest_.exact(r.pages,first,count),"exact",error))return false;
            first+=count;
        }
        return sync(r.stream,forest_.finish(out_),"finish",error);
    }
protected:
    explicit ForestOperator(bool zero,bool force):zero_(zero),force_(force){}
public:
    ~ForestOperator()override{
        if(anchors_)cudaFree(anchors_);if(out_)cudaFree(out_);if(status_)cudaFree(status_);
        if(k_)cudaFree(k_);if(v_)cudaFree(v_);
    }
    bool observe(const Row& r,const int32_t* ids,const htrc_modules::Plan& plan,bool replace,
                 const float*& result,std::string& error)override{
        result=nullptr;
        if((!ready_&&!init(r,error))||!extend(r,error)||!evaluate(r,ids,0.f,plan.rho,true,error))return false;
        std::vector<float> ref(Q*D),got(Q*D);
        if(!sync(r.stream,cudaMemcpyAsync(ref.data(),r.native_output,ref.size()*4,cudaMemcpyDeviceToHost,r.stream),"native output",error)||
           !sync(r.stream,cudaMemcpyAsync(got.data(),out_,got.size()*4,cudaMemcpyDeviceToHost,r.stream),"exact output",error))return false;
        double squared=0,norm=0;
        for(size_t i=0;i<ref.size();++i){
            if(!std::isfinite(ref[i])||!std::isfinite(got[i])){error="attention nonfinite parity output";return false;}
            double d=(double)got[i]-ref[i];squared+=d*d;norm+=(double)ref[i]*ref[i];
        }
        double rel=std::sqrt(squared/std::max(norm,1e-20));
        if(rel>0.02){error="attention lambda=0 parity failed: "+std::to_string(rel);return false;}
        std::fprintf(stderr,"attention operator=%s prefix=%d exact_relL2=%.9g summaries=%d\n",plan.op.c_str(),r.tokens,rel,forest_.closed_leaves());
        if(replace){
            if(!evaluate(r,ids,plan.lambda,plan.rho,force_,error))return false;
            result=out_;
        }
        return true;
    }
};
class TreeFirstOperator final:public ForestOperator{public:TreeFirstOperator():ForestOperator(false,false){}};
class DenseOperator final:public ForestOperator{public:DenseOperator():ForestOperator(true,true){}};
class ZeroAnchorOperator final:public ForestOperator{public:ZeroAnchorOperator():ForestOperator(true,false){}};
} // namespace
std::unique_ptr<Selector> make_selector(const std::string& name){
#define HTRC_ENTRY(id, cls) if(name==#id)return std::make_unique<cls>();
    HTRC_SELECTOR_MODULES(HTRC_ENTRY)
#undef HTRC_ENTRY
    return nullptr;
}
std::unique_ptr<Operator> make_operator(const std::string& name){
#define HTRC_ENTRY(id, cls, lam, rho) if(name==#id)return std::make_unique<cls>();
    HTRC_OPERATOR_MODULES(HTRC_ENTRY)
#undef HTRC_ENTRY
    return nullptr;
}
bool Prefill::row(int capacity,int start,int tokens,const strata::kernels::QsaShapes& s,
                  const float* pooled,const float* dead,const float* iq,const float* q,
                  const int32_t* ids,const int32_t* step,const Pages& p,float* native_output,
                  const htrc_modules::Plan& plan,bool replace,cudaStream_t stream,std::string& error){
    cudaStreamCaptureStatus capture;
    if(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess||capture!=cudaStreamCaptureStatusNone){
        error="attention modules are not CUDA Graph safe";return false;
    }
    if(!plan.experimental()||!htrc_modules::selector_exists(plan.selector)||!htrc_modules::operator_spec(plan.op)||
       capacity<1||capacity>max_prefix||start!=seen_||tokens<=start||tokens>capacity||
       (selector_&&(!(plan_==plan)||capacity_!=capacity||stream_!=stream))||
       s.n_head!=Q||s.n_head_kv!=H||s.head_dim!=D||s.idx_n_head!=4||s.idx_dim!=128||
       s.idx_block!=4||s.idx_top_k!=2048||s.page_size!=4||p.page_size!=4||
       p.logical_pages<(tokens+3)/4||p.physical_pages<1||!p.k||!p.v||!p.table||
       !pooled||!dead||!iq||!q||!ids||!step||!native_output||
       !std::isfinite(plan.lambda)||plan.lambda<0.f||plan.lambda>1.f||!std::isfinite(plan.rho)||plan.rho<0.f||
       replace!=(plan.replace&&tokens==capacity)||(replace&&(tokens<=budget||plan.lambda<=0.f))){
        error="attention module geometry, ownership or plan mismatch";return false;
    }
    if(!selector_){
        selector_=make_selector(plan.selector);operator_=make_operator(plan.op);
        if(!selector_||!operator_){error="attention module factory unavailable";return false;}
        plan_=plan;capacity_=capacity;stream_=stream;
    }
    int32_t hs[4];
    if(!sync(stream,cudaMemcpyAsync(hs,step,sizeof(hs),cudaMemcpyDeviceToHost,stream),"step",error))return false;
    int width=std::min(tokens,budget);
    if(hs[0]!=tokens-1||hs[1]!=tokens||hs[2]!=tokens/4||hs[3]!=width){
        error="attention module native step mismatch";return false;
    }
    Row row{capacity,start,tokens,width,s,pooled,dead,iq,q,ids,step,p,native_output,stream};
    const int32_t* selected=nullptr;const float* output=nullptr;
    if(!selector_->select(row,selected,error))return false;
    if(!selected){error="attention selector returned no IDs";return false;}
    if(!operator_->observe(row,selected,plan,replace,output,error))return false;
    if((output!=nullptr)!=replace){error="attention operator violated publication contract";return false;}
    if(replace){
        if(!sync(stream,cudaMemcpyAsync(native_output,output,Q*D*sizeof(float),cudaMemcpyDeviceToDevice,stream),"publish output",error))return false;
        std::fprintf(stderr,"attention replaced final prefill row: index=%s op=%s lambda=%.9g rho=%.9g\n",
                     plan.selector.c_str(),plan.op.c_str(),plan.lambda,plan.rho);
    }
    seen_=tokens;return true;
}
} // namespace htrc_modular
