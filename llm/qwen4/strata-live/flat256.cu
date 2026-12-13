#include "htrc_hot_v1.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cmath>
#include <new>
namespace {
constexpr int D=256,H=2,Q=16,L=256,X=32,Y=8,NS=2051,CAP=1048576;
struct Pages {const void *k,*v;const uint16_t *ks,*vs;const int32_t* pages;int logical,physical;};
struct State {
    cudaStream_t s=nullptr;int cap=0,nb=0,np=0;
    float *sk=nullptr,*sv=nullptr,*rk=nullptr,*rv=nullptr,*pl=nullptr,*po=nullptr;
    int* rc=nullptr;
    ~State(){if(sk)cudaFree(sk);if(sv)cudaFree(sv);if(rk)cudaFree(rk);if(rv)cudaFree(rv);if(pl)cudaFree(pl);if(po)cudaFree(po);if(rc)cudaFree(rc);}
};
__device__ void bad(int* e){atomicExch(e,1);}
__device__ int index(const Pages& p,int t,int h,int d) {
    const int slot=p.pages[t/4];
    return slot>=0&&slot<p.physical?((slot*H+h)*4+t%4)*D+d:-1;
}
template<bool I> __device__ float val(const void* a,const uint16_t* s,int i) {
    if constexpr(I)return static_cast<const int8_t*>(a)[i]*__half2float(__ushort_as_half(s[i/64]));
    else return __half2float(static_cast<const __half*>(a)[i]);
}
__global__ void validate(const int32_t* ids,const int32_t* step,int cap,int* err) {
    const int t=threadIdx.x,n=step[1],ns=step[3];
    if(n<1||n>cap||ns<1||ns>n||ns>NS){if(t==0)bad(err);return;}
    for(int i=t;i<ns;i+=blockDim.x)if(ids[i]<0||ids[i]>=n||(i&&ids[i]<=ids[i-1]))bad(err);
}
template<bool I> __global__ void update(Pages p,const int32_t* step,const int* pos,float* sk,float* sv,int* err){
    if(*err)return;
    const int n=step[1],prev=*pos,last=(n-1)/L,h=blockIdx.y,d=threadIdx.x;
    const bool append=prev>0&&n==prev+1;
    if(append){
        if(blockIdx.x!=0)return;
        const int ix=index(p,n-1,h,d);if(ix<0){bad(err);return;}
        const int j=(last*H+h)*D+d;bool fresh=(n-1)%L==0;
        sk[j]=(fresh?0.f:sk[j])+val<I>(p.k,p.ks,ix);
        sv[j]=(fresh?0.f:sv[j])+val<I>(p.v,p.vs,ix);
        return;
    }
    for(int b=blockIdx.x;b<=last;b+=gridDim.x){
        float k=0.f,v=0.f;
        for(int t=b*L;t<min(n,(b+1)*L);++t){
            const int ix=index(p,t,h,d);if(ix<0){bad(err);return;}
            k+=val<I>(p.k,p.ks,ix);v+=val<I>(p.v,p.vs,ix);
        }
        const int j=(b*H+h)*D+d;sk[j]=k;sv[j]=v;
    }
}
__device__ int lower(const int* a,int n,int x){
    int l=0,r=n;while(l<r){const int m=(l+r)>>1;if(a[m]<x)l=m+1;else r=m;}return l;
}
template<bool I> __global__ void exclude(Pages p,const int* step,const int* ids,const float* sk,const float* sv,
    float* rk,float* rv,int* rc,int* err){
    const int d=threadIdx.x,h=blockIdx.y,b=blockIdx.x,n=step[1],ns=step[3];
    if(*err||b*L>=n)return;
    const int end=min(n,(b+1)*L);
    __shared__ int lo,hi;
    if(d==0){lo=lower(ids,ns,b*L);hi=lower(ids,ns,end);}
    __syncthreads();
    const int c=end-b*L-(hi-lo),j=(b*H+h)*D+d;
    if(d==0&&h==0)rc[b]=c;
    if(c<=0)return;
    float k=sk[j],v=sv[j];
    for(int i=lo;i<hi;++i){
        const int ix=index(p,ids[i],h,d);if(ix<0){bad(err);return;}
        k-=val<I>(p.k,p.ks,ix);v-=val<I>(p.v,p.vs,ix);
    }
    const float inv=1.f/c;rk[j]=k*inv;rv[j]=v*inv;
}
__device__ float reduce(float z,float* sm){
    const int tid=threadIdx.x,l=tid&31;
    for(int k=16;k;k>>=1)z+=__shfl_down_sync(0xffffffffu,z,k);
    if(!l)sm[tid/32]=z;
    __syncthreads();
    if(!tid){float s=0;for(int i=0;i<8;++i)s+=sm[i];sm[8]=s;}
    __syncthreads();
    float v=sm[8];__syncthreads();return v;
}
template<bool I> __global__ void partials(Pages p,const float* q,const int* ids,const int* step,
    const float* rk,const float* rv,const int* rc,int part_cap,float lam,float* pl,float* po,int* err) {
    if(*err)return;
    const int d=threadIdx.x,h=blockIdx.y/8,head=blockIdx.y,part=blockIdx.x;
    const int n=step[1],ns=step[3],ne=(ns+X-1)/X,nb=(n+L-1)/L;
    if(part>=ne+(lam>0?(nb+Y-1)/Y:0))return;
    const bool ex=part<ne;const int st=ex?part*X:(part-ne)*Y;
    const int end=ex?min(ns,st+X):min(nb,st+Y);
    const float qi=q[head*D+d]*.0625f;
    float m=-CUDART_INF_F, den=0.f, out=0.f;
    __shared__ float tmp[9];
    for(int j=st;j<end;++j){
        if(!ex&&!rc[j])continue;
        const int ix=ex?index(p,ids[j],h,d):(j*H+h)*D+d;
        if(ix<0){bad(err);return;}
        float l=reduce(qi*(ex?val<I>(p.k,p.ks,ix):rk[ix]),tmp);
        if(!ex)l+=logf(lam*rc[j]);
        const float m1=fmaxf(l,m);
        const float u=expf(m-m1),w=expf(l-m1);
        out=out*u+w*(ex?val<I>(p.v,p.vs,ix):rv[ix]);den=den*u+w;m=m1;
    }
    const int k=part_cap*head+part;
    if(!d)pl[k]=den>0?m+logf(den):-CUDART_INF_F;
    po[k*D+d]=den>0?out/den:0.f;
}
__global__ void finish(const int* step,int part_cap,float lam,const float* pl,const float* po,float* out,int* err,int* pos){
    if(*err)return;
    const int h=blockIdx.x,d=threadIdx.x,n=step[1],ns=step[3];
    const int nb=(n+L-1)/L, np=(ns+X-1)/X+(lam>0?(nb+Y-1)/Y:0);
    const int k=h*part_cap;float m=-CUDART_INF_F;
    for(int i=0;i<np;++i)m=fmaxf(m,pl[k+i]);
    float acc=0.f,w=0.f;
    for(int i=0;i<np;++i){
        const float b=expf(pl[k+i]-m);w+=b;acc+=b*po[(k+i)*D+d];
    }
    const float z=acc/w;
    if(!isfinite(z))bad(err);
    out[h*D+d]=z;
}
__global__ void mark(const int* step,const int* err,int* pos){if(!*err)*pos=step[1];}
cudaError_t init(void** out,int cap,const float* unused,cudaStream_t s) noexcept {
    if(!out||!unused||!s||cap<1||cap>CAP)return cudaErrorInvalidValue;
    *out=nullptr;State* f=new(std::nothrow) State;
    if(!f)return cudaErrorMemoryAllocation;
    f->cap=cap;f->s=s;f->nb=(cap+L-1)/L;f->np=(NS+X-1)/X+(f->nb+Y-1)/Y;
    size_t b=(size_t)f->nb*H*D,m=(size_t)f->np*Q;
    cudaError_t e=cudaSuccess;
    if((e=cudaMalloc(&f->sk,b*4))!=cudaSuccess||(e=cudaMalloc(&f->sv,b*4))!=cudaSuccess||
       (e=cudaMalloc(&f->rk,b*4))!=cudaSuccess||(e=cudaMalloc(&f->rv,b*4))!=cudaSuccess||
       (e=cudaMalloc(&f->rc,f->nb*4))!=cudaSuccess||(e=cudaMalloc(&f->pl,m*4))!=cudaSuccess||
       (e=cudaMalloc(&f->po,m*D*4))!=cudaSuccess){delete f;return e;}
    *out=f;return cudaSuccess;
}
template<bool I> cudaError_t launch(void* ff,Pages p,const float* q,const int* ids,const int* step,float lam,
       float rho,float* out,int* err,int* pos) noexcept {
    State* f=static_cast<State*>(ff);
    if(!f||!p.k||!p.v||!p.pages||!q||!ids||!step||!out||!err||!pos||p.logical<(f->cap+3)/4||
       p.physical<1||p.physical>(CAP+3)/4||!std::isfinite(lam)||lam<0||lam>1||!std::isfinite(rho)||rho<0)
       return cudaErrorInvalidValue;
    auto s=f->s;
    validate<<<1,D,0,s>>>(ids,step,f->cap,err);
    // Keep the cache up to date even when lambda=0; callers may change it without re-creating the module.
    update<I><<<dim3((f->nb<64?f->nb:64),H),D,0,s>>>(p,step,pos,f->sk,f->sv,err);
    if(lam>0)exclude<I><<<dim3(f->nb,H),D,0,s>>>(p,step,ids,f->sk,f->sv,f->rk,f->rv,f->rc,err);
    partials<I><<<dim3(f->np,Q),D,0,s>>>(p,q,ids,step,f->rk,f->rv,f->rc,f->np,lam,f->pl,f->po,err);
    finish<<<Q,D,0,s>>>(step,f->np,lam,f->pl,f->po,out,err,pos);
    mark<<<1,1,0,s>>>(step,err,pos);
    return cudaGetLastError();
}
cudaError_t fp16(void* f,const HtrcPagesV1* p,const float* q,const int* ids,const int* step,float l,float r,
                 float* out,int* err,int* pos) noexcept {
    if(!p||p->page_size!=4)return cudaErrorInvalidValue;
    return launch<false>(f,{p->k,p->v,nullptr,nullptr,p->table,p->logical_pages,p->physical_pages},q,ids,step,l,r,out,err,pos);
}
void destroy(void* p) noexcept {delete static_cast<State*>(p);}
const HtrcModuleV1 api{1,sizeof(HtrcModuleV1),L,Q,H,D,4,init,fp16,destroy};
}
extern "C" __declspec(dllexport) const HtrcModuleV1* strata_htrc_query_v1() noexcept {return &api;}
extern "C" __declspec(dllexport) cudaError_t strata_htrc_enqueue_int8_v1(
    void* f,const HtrcPagesInt8V1* p,const float* q,const int* ids,const int* step,float l,float r,
    float* out,int* err,int* pos) noexcept {
    if(!p||p->page_size!=4||!p->k_scale||!p->v_scale)return cudaErrorInvalidValue;
    return launch<true>(f,{p->k,p->v,p->k_scale,p->v_scale,p->table,p->logical_pages,p->physical_pages},q,ids,step,l,r,out,err,pos);
}

