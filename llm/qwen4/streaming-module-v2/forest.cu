// Experimental L64 V2 derivative, pinned V1 forest a2713cf5b1dd8408a6d7f7446f9b31cd6d70777c.
#include "forest.hpp"
#include "tier_reader.cuh"
#include "stream_capacity.hpp"
#include <algorithm>
#include <cmath>
#include <climits>
#include <math_constants.h>

namespace htrc_attn {
namespace {
constexpr unsigned FULL=0xffffffffu;
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for(int off=16;off>0;off>>=1)x+=__shfl_xor_sync(FULL,x,off);
    return x;
}
__device__ float reduce(float x,float* tmp) {
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(FULL,x,d);
    if(threadIdx.x%32==0)tmp[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x==0){float s=0;for(int i=0;i<8;++i)s+=tmp[i];tmp[8]=s;}
    __syncthreads();float out=tmp[8];__syncthreads();return out;
}
__device__ void fail(int* status){atomicExch(status,1);}
__device__ bool has(const int32_t* ids,int n,int t){
    int lo=0,hi=n;
    while(lo<hi){int m=lo+(hi-lo)/2;if(ids[m]<t)lo=m+1;else hi=m;}
    return lo<n&&ids[lo]==t;
}
__device__ bool overlaps(const int32_t* ids,int n,int first,int end){
    int lo=0,hi=n;
    while(lo<hi){int m=lo+(hi-lo)/2;if(ids[m]<first)lo=m+1;else hi=m;}
    return lo<n&&ids[lo]<end;
}
__device__ size_t leaf_offset(const Pages& p,bool paged,int leaf,int t,int h,int d){
    if(!paged)return ((size_t)leaf*L+t)*H*D+h*D+d;
    const int token=leaf*L+t,page=p.table[token/p.page_size];
    if(page<0||page>=p.physical_pages)return ~(size_t)0;
    return (((size_t)page*H+h)*p.page_size+token%p.page_size)*D+d;
}
// One CTA per (leaf, KV head), one thread per feature. Stable tilted moments.
__global__ void leaves(const __half* k,const __half* v,int first,int count,
                       const float* a,float* g,float* u,float* z,float* r,int* status,
                       Pages pages={},const int32_t* step=nullptr,const int* live=nullptr){
    int local=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    if(live){
        if(__syncthreads_or(d==0 && atomicAdd(status,0)!=0))return;
        if(local<*live/L||local>=step[1]/L)return;
    }
    int node=(first+local)*H+h;
    __shared__ float tmp[9],logits[L],weights[L];
    float kk[L];
    for(int t=0;t<L;++t){
        const size_t ix=leaf_offset(pages,live!=nullptr,local,t,h,d);
        if(ix==~(size_t)0){if(d==0)fail(status);return;}
        kk[t]=__half2float(k[ix]);
        float p=reduce(kk[t]*a[h*D+d],tmp);
        if(d==0)logits[t]=p;
    }
    __syncthreads();
    if(d==0){
        float m=-CUDART_INF_F;for(int t=0;t<L;++t)m=fmaxf(m,logits[t]);
        float den=0;for(int t=0;t<L;++t){weights[t]=expf(logits[t]-m);den+=weights[t];}
        z[node]=m+logf(den);
        for(int t=0;t<L;++t)weights[t]/=den;
        if(!isfinite(z[node]))fail(status);
    }
    __syncthreads();
    float mean=0,val=0;
    for(int t=0;t<L;++t){
        const size_t ix=leaf_offset(pages,live!=nullptr,local,t,h,d);
        mean+=weights[t]*kk[t];val+=weights[t]*__half2float(v[ix]);
    }
    g[(size_t)node*D+d]=mean;u[(size_t)node*D+d]=val;
    if(!isfinite(mean)||!isfinite(val))fail(status);
    float radius=0;
    for(int t=0;t<L;++t){
        float e=kk[t]-mean;float dist=reduce(e*e,tmp);
        if(d==0)radius=fmaxf(radius,sqrtf(dist));
    }
    if(d==0)r[node]=radius;
}
// Exact same-anchor log-mass and mean merge; radius is a heuristic here.
__global__ void parents(int first,int prev_off,int off,float* g,float* u,float* z,float* r,int* status,
                        int size=0,const int32_t* step=nullptr,const int* live=nullptr){
    int h=blockIdx.y,d=threadIdx.x;
    int p_begin=first+blockIdx.x, p_end=p_begin+1, p_step=gridDim.x;
    if(live){
        if(__syncthreads_or(d==0 && atomicAdd(status,0)!=0))return;
        const int lo=*live/size, hi=step[1]/size;
        if(lo>=hi)return;
        p_begin=lo+blockIdx.x; p_end=hi;
    }
    __shared__ float weights[F],tmp[9];
    for(int p=p_begin;p<p_end;p+=p_step){
        int node=(off+p)*H+h;
        if(d==0){
            float m=-CUDART_INF_F;
            for(int c=0;c<F;++c)m=fmaxf(m,z[(prev_off+p*F+c)*H+h]);
            float den=0;
            for(int c=0;c<F;++c){weights[c]=expf(z[(prev_off+p*F+c)*H+h]-m);den+=weights[c];}
            z[node]=m+logf(den);
            for(int c=0;c<F;++c)weights[c]/=den;
            if(!isfinite(z[node]))fail(status);
        }
        __syncthreads();
        float mg=0,mu=0;
        for(int c=0;c<F;++c){
            size_t i=(size_t)((prev_off+p*F+c)*H+h)*D+d;
            mg+=weights[c]*g[i];mu+=weights[c]*u[i];
        }
        g[(size_t)node*D+d]=mg;u[(size_t)node*D+d]=mu;
        if(!isfinite(mg)||!isfinite(mu))fail(status);
        float rad=0;
        for(int c=0;c<F;++c){
            int child=(prev_off+p*F+c)*H+h;
            float delta=g[(size_t)child*D+d]-mg;
            float dist=reduce(delta*delta,tmp);
            if(d==0)rad=fmaxf(rad,r[child]+sqrtf(dist));
        }
        if(d==0)r[node]=rad;
        __syncthreads();
    }
}
struct Geometry {int levels;int offsets[MAX_LEVELS];int sizes[MAX_LEVELS];};
__global__ void validate(const float* q,const int32_t* ids,int ns,int tokens,int* status){
    for(int i=threadIdx.x;i<Q*D;i+=blockDim.x)if(!isfinite(q[i]))fail(status);
    for(int i=threadIdx.x;i<ns;i+=blockDim.x)
        if(ids[i]<0||ids[i]>=tokens||(i&&ids[i]<=ids[i-1]))fail(status);
}
__global__ void graph_validate(const float* q,const int32_t* ids,const int32_t* step,
                               int capacity,int closed,int* status,const int* live){
    int tokens=step[1],ns=step[3];
    int previous=live?*live:0;
    if(tokens<1||tokens>capacity||ns<1||ns>tokens||ns>2051||
       (live?(previous<0||(previous!=0&&tokens!=previous+1)):tokens/L>closed)){
        if(threadIdx.x==0)fail(status);return;
    }
    for(int i=threadIdx.x;i<Q*D;i+=blockDim.x)if(!isfinite(q[i]))fail(status);
    for(int i=threadIdx.x;i<ns;i+=blockDim.x)
        if(ids[i]<0||ids[i]>=tokens||(i&&ids[i]<=ids[i-1]))fail(status);
}
// Warp-per-Q-head tree planner (<<<Q, 32>>>): zero __syncthreads(), coalesced float4
// loads of g/u, register-resident delta/acc, identical exact DFS semantics.
__global__ void plan_tree(Geometry geo,const float* q,const int32_t* ids,int ns,int tokens,
                          float lam,float rho,bool force,const float* a,const float* g,
                          const float* u,const float* z,const float* r,unsigned* masks,
                          float* mass,float* value,int* status,const int32_t* step=nullptr){
    const int lane=threadIdx.x, j=blockIdx.x, h=j/G;
    if(step){
        int bad=lane==0?(atomicAdd(status,0)!=0):0;
        if(__shfl_sync(FULL,bad,0))return;
        tokens=step[1];ns=step[3];
    }
    const float4* q4=reinterpret_cast<const float4*>(q+(size_t)j*D);
    const float4* a4=reinterpret_cast<const float4*>(a+(size_t)h*D);
    const float4 q0=q4[lane], q1=q4[32+lane];
    const float4 ah0=a4[lane], ah1=a4[32+lane];
    const float4 d0=make_float4(q0.x*0.0625f-ah0.x,q0.y*0.0625f-ah0.y,q0.z*0.0625f-ah0.z,q0.w*0.0625f-ah0.w);
    const float4 d1=make_float4(q1.x*0.0625f-ah1.x,q1.y*0.0625f-ah1.y,q1.z*0.0625f-ah1.z,q1.w*0.0625f-ah1.w);
    const float norm=warp_sum(fmaf(d0.x,d0.x,fmaf(d0.y,d0.y,fmaf(d0.z,d0.z,d0.w*d0.w)))
                             +fmaf(d1.x,d1.x,fmaf(d1.y,d1.y,fmaf(d1.z,d1.z,d1.w*d1.w))));
    const float dn=sqrtf(norm);
    const float loglam=lam>0.f?logf(lam):0.f;

    __shared__ int sl[MAX_LEVELS*F+F], si[MAX_LEVELS*F+F];
    float4 acc0=make_float4(0.f,0.f,0.f,0.f), acc1=make_float4(0.f,0.f,0.f,0.f);
    float logmass=-CUDART_INF_F;

    for(int rootlevel=geo.levels-1;rootlevel>=0;--rootlevel){
        int size=geo.sizes[rootlevel],full=tokens/size;
        int begin=rootlevel==geo.levels-1?0:(tokens/(size*F))*F;
        for(int root=begin;root<full;++root){
            int sp=0;
            if(lane==0){sl[0]=rootlevel;si[0]=root;sp=1;}
            while(__shfl_sync(FULL,sp,0)!=0){
                int accept=0, node=0;
                if(lane==0){
                    --sp;
                    const int level=sl[sp], index=si[sp];
                    const int start=index*geo.sizes[level], end=start+geo.sizes[level];
                    node=(geo.offsets[level]+index)*H+h;
                    const bool hit=overlaps(ids,ns,start,end);
                    accept=(lam>0.f&&!force&&!hit&&dn*r[node]<=rho)?1:0;
                    if(!accept){
                        if(level==0){
                            if(lam>0.f||hit)atomicOr(masks+index,1u<<j);
                        }else if(lam>0.f||hit){
                            if(sp+F>MAX_LEVELS*F+F)fail(status);
                            else for(int c=F-1;c>=0;--c){sl[sp]=level-1;si[sp++]=index*F+c;}
                        }
                    }
                }
                accept=__shfl_sync(FULL,accept,0);
                if(accept){
                    node=__shfl_sync(FULL,node,0);
                    const float4* g4=reinterpret_cast<const float4*>(g+(size_t)node*D);
                    const float4 gv0=g4[lane], gv1=g4[32+lane];
                    const float dot=warp_sum(fmaf(d0.x,gv0.x,fmaf(d0.y,gv0.y,fmaf(d0.z,gv0.z,d0.w*gv0.w)))
                                            +fmaf(d1.x,gv1.x,fmaf(d1.y,gv1.y,fmaf(d1.z,gv1.z,d1.w*gv1.w))));
                    float oldw=0.f, neww=0.f;
                    if(lane==0){
                        const float logz=z[node]+dot+loglam;
                        const float m=fmaxf(logmass,logz);
                        const float x=expf(logmass-m), y=expf(logz-m), den=x+y;
                        const float merged=m+logf(den);
                        oldw=x/den; neww=y/den; logmass=merged;
                        if(!isfinite(merged))fail(status);
                    }
                    oldw=__shfl_sync(FULL,oldw,0);
                    neww=__shfl_sync(FULL,neww,0);
                    const float4* u4=reinterpret_cast<const float4*>(u+(size_t)node*D);
                    const float4 uv0=u4[lane], uv1=u4[32+lane];
                    acc0.x=fmaf(oldw,acc0.x,neww*uv0.x); acc0.y=fmaf(oldw,acc0.y,neww*uv0.y);
                    acc0.z=fmaf(oldw,acc0.z,neww*uv0.z); acc0.w=fmaf(oldw,acc0.w,neww*uv0.w);
                    acc1.x=fmaf(oldw,acc1.x,neww*uv1.x); acc1.y=fmaf(oldw,acc1.y,neww*uv1.y);
                    acc1.z=fmaf(oldw,acc1.z,neww*uv1.z); acc1.w=fmaf(oldw,acc1.w,neww*uv1.w);
                }
            }
        }
    }
    if(lane==0&&tokens%L&&(lam>0.f||overlaps(ids,ns,tokens/L*L,tokens)))
        atomicOr(masks+tokens/L,1u<<j);
    if(lane==0)mass[j]=logmass;
    float4* v4=reinterpret_cast<float4*>(value+(size_t)j*D);
    v4[lane]=acc0; v4[32+lane]=acc1;
}
// One block per (leaf, KV head). Load each required raw K/V feature ONCE,
// share across all eight query heads. Each head retains its own normalization.
// A page must exist only if at least one head actually needs the token.
__global__ void exact_leaf(Pages p,int first,int tokens,const unsigned* masks,
                           const float* q,const int32_t* ids,int ns,float lam,
                           float* pm,float* pv,int* status,const int32_t* step=nullptr){
    int leaf=first+blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    if(step){
        if(__syncthreads_or(threadIdx.x==0 && atomicAdd(status,0)!=0))return;
        tokens=step[1];ns=step[3];
        if(leaf>=(tokens+L-1)/L)return;
    }
    unsigned bits=(masks[leaf]>>(h*G))&255u;
    __shared__ float tmp[9],wm[G],wv[G],lm[G],shared_k[D],shared_v[D];
    float accum[G]={};
    if(d<G)lm[d]=-CUDART_INF_F;
    __syncthreads();
    int end=min(tokens,(leaf+1)*L);
    for(int t=leaf*L;t<end&&bits;++t){
        bool selected=has(ids,ns,t);
        if(lam==0&&!selected)continue;
        int lp=t/p.page_size;
        int phys=lp<p.logical_pages?p.table[lp]:-1;
        if(phys<0||phys>=p.physical_pages){if(d==0)fail(status);continue;}
        size_t i=(((size_t)phys*H+h)*p.page_size+t%p.page_size)*D+d;
        shared_k[d]=__half2float(p.k[i]);shared_v[d]=__half2float(p.v[i]);
        __syncthreads();
        if(!isfinite(shared_k[d])||!isfinite(shared_v[d]))fail(status);
        for(int j=0;j<G;++j){
            if(!(bits&(1u<<j)))continue;
            float dot=reduce(q[(h*G+j)*D+d]*shared_k[d]/16.f,tmp);
            float x=dot+(selected?0.f:logf(lam));
            if(d==0){
                float m=fmaxf(lm[j],x);
                float a=expf(lm[j]-m),b=expf(x-m),den=a+b;
                wm[j]=a/den;wv[j]=b/den;lm[j]=m+logf(den);
                if(!isfinite(lm[j]))fail(status);
            }
            __syncthreads();
            accum[j]=wm[j]*accum[j]+wv[j]*shared_v[d];
            __syncthreads();
        }
    }
    for(int j=0;j<G;++j){
        int ix=blockIdx.x*Q+h*G+j;
        if(d==0)pm[ix]=lm[j];
        pv[(size_t)ix*D+d]=accum[j];
    }
}
__global__ void __launch_bounds__(256, 1) leaves_tier(htrc_stream_v2::Pages pages,
                       const float* a,float* g,float* u,float* z,float* r,int* status,
                       const int32_t* step,const int* live){
    const int h=blockIdx.y, d=threadIdx.x;
    if(__syncthreads_or(d==0 && atomicAdd(status,0)!=0))return;
    const int lo=*live/L, hi=step[1]/L;
    if(lo>=hi)return;
    __shared__ float tmp[9], logits[L], weights[L];
    __shared__ float sk[4][D], sv[4][D];
    __shared__ htrc_stream_v2::PageStageSmem stg;
    const float ah=a[h*D+d];
    float kk[L], vv[L];
    for(int local=lo+blockIdx.x; local<hi; local+=gridDim.x){
        const int node=local*H+h;
        for(int pg=0;pg<L/4;++pg){
            const bool ok=htrc_stream_v2::load_page_coalesced(pages,local*16+pg,4,h,d,step[1]-1,stg,sk,sv);
            if(__syncthreads_or(!ok)){if(d==0)fail(status);return;}
            #pragma unroll
            for(int pt=0;pt<4;++pt){
                const int t=pg*4+pt;
                const float kv=sk[pt][d];
                kk[t]=kv; vv[t]=sv[pt][d];
                const float p=reduce(kv*ah,tmp);
                if(d==0)logits[t]=p;
            }
            __syncthreads();
        }
        if(d==0){
            float m=-CUDART_INF_F;for(int t=0;t<L;++t)m=fmaxf(m,logits[t]);
            float den=0;for(int t=0;t<L;++t){weights[t]=expf(logits[t]-m);den+=weights[t];}
            z[node]=m+logf(den);
            for(int t=0;t<L;++t)weights[t]/=den;
            if(!isfinite(z[node]))fail(status);
        }
        __syncthreads();
        float mean=0,val=0;
        for(int t=0;t<L;++t){
            mean=fmaf(weights[t],kk[t],mean);
            val=fmaf(weights[t],vv[t],val);
        }
        g[(size_t)node*D+d]=mean;u[(size_t)node*D+d]=val;
        if(!isfinite(mean)||!isfinite(val))fail(status);
        float radius=0;
        for(int t=0;t<L;++t){
            const float e=kk[t]-mean;
            const float dist=reduce(e*e,tmp);
            if(d==0)radius=fmaxf(radius,sqrtf(dist));
        }
        if(d==0)r[node]=radius;
        __syncthreads();
    }
}

// 8-warp GQA page-tiled exact partition evaluator:
//  - Preloads query[8] into registers once per warp (j = d >> 5, lane = d & 31).
//  - Evaluates all G=8 query heads concurrently with coalesced 128-bit uint4 page
//    staging (`load_page_coalesced`), 1 locate() per 4-token page, and 2 barriers/page.
__global__ void exact_partition_tier(htrc_stream_v2::Pages p,int scratch,const unsigned* masks,
                           const float* q,const int32_t* ids,float lam,
                           float* pm,float* pv,int* status,const int32_t* step){
    if(__syncthreads_or(threadIdx.x==0 && atomicAdd(status,0)!=0))return;
    const int h=blockIdx.y, d=threadIdx.x, tokens=step[1], ns=step[3];
    const auto part=htrc_stream_capacity::partition(tokens,L,scratch);
    if(blockIdx.x>=unsigned(part.groups))return;
    const int first=int(blockIdx.x)*part.span;
    const int last=min(htrc_stream_capacity::leaf_count(tokens,L),first+part.span);

    const int j=d>>5, lane=d&31, qhead=h*G+j;
    float query[D/32];
    #pragma unroll
    for(int f=0;f<D/32;++f) query[f]=q[qhead*D+f*32+lane]*0.0625f;
    const float loglam=(lam>0.f)?logf(lam):0.f;

    __shared__ float sk[4][D], sv[4][D];
    __shared__ htrc_stream_v2::PageStageSmem stg;
    __shared__ unsigned s_pg_sel;

    float lm=-CUDART_INF_F;
    float acc[D/32]={};

    for(int leaf=first;leaf<last;++leaf){
        const unsigned bits=(masks[leaf]>>(h*G))&255u;
        if(!bits)continue;
        const bool active=((bits>>j)&1u)!=0u;
        const int leaf_begin=leaf*L;
        const int end=min(tokens,leaf_begin+L);
        const int npages=(end-leaf_begin+3)/4;
        for(int pg=0;pg<npages;++pg){
            const int t0=leaf_begin+pg*4;
            const int pcnt=min(4,end-t0);
            if(d==0){
                unsigned sel=0u;
                for(int pt=0;pt<pcnt;++pt) if(has(ids,ns,t0+pt)) sel|=(1u<<pt);
                s_pg_sel=sel;
            }
            __syncthreads();
            const unsigned pg_sel=s_pg_sel;
            if(lam==0.f && pg_sel==0u) continue;

            const bool ok=htrc_stream_v2::load_page_coalesced(p,t0/4,pcnt,h,d,tokens-1,stg,sk,sv);
            if(!ok) fail(status);
            __syncthreads();
            if(stg.tier==int(htrc_stream_v2::invalid)) continue;

            if(active){
                float sc[4];
                #pragma unroll
                for(int pt=0;pt<4;++pt){
                    const bool hit=((pg_sel>>pt)&1u)!=0u;
                    if(pt<pcnt && (hit || lam>0.f)){
                        float dot=0.f;
                        #pragma unroll
                        for(int f=0;f<D/32;++f) dot=fmaf(query[f],sk[pt][f*32+lane],dot);
                        dot=warp_sum(dot);
                        sc[pt]=dot+(hit?0.f:loglam);
                    } else {
                        sc[pt]=-CUDART_INF_F;
                    }
                }
                const float pmax=fmaxf(fmaxf(sc[0],sc[1]),fmaxf(sc[2],sc[3]));
                if(pmax>-CUDART_INF_F){
                    const float mn=fmaxf(lm,pmax);
                    const float ea=(lm>-CUDART_INF_F)?expf(lm-mn):0.f;
                    const float e0=(sc[0]>-CUDART_INF_F)?expf(sc[0]-mn):0.f;
                    const float e1=(sc[1]>-CUDART_INF_F)?expf(sc[1]-mn):0.f;
                    const float e2=(sc[2]>-CUDART_INF_F)?expf(sc[2]-mn):0.f;
                    const float e3=(sc[3]>-CUDART_INF_F)?expf(sc[3]-mn):0.f;
                    const float den=ea+e0+e1+e2+e3;
                    const float inv=1.f/den;
                    const float wa=ea*inv, w0=e0*inv, w1=e1*inv, w2=e2*inv, w3=e3*inv;
                    lm=mn+logf(den);
                    if(lane==0 && !isfinite(lm)) fail(status);
                    #pragma unroll
                    for(int f=0;f<D/32;++f){
                        const int col=f*32+lane;
                        float vmix=wa*acc[f];
                        if(w0>0.f) vmix=fmaf(w0,sv[0][col],vmix);
                        if(w1>0.f) vmix=fmaf(w1,sv[1][col],vmix);
                        if(w2>0.f) vmix=fmaf(w2,sv[2][col],vmix);
                        if(w3>0.f) vmix=fmaf(w3,sv[3][col],vmix);
                        acc[f]=vmix;
                    }
                }
            }
            __syncthreads();
        }
    }
    const int ix=blockIdx.x*Q+qhead;
    if(lane==0)pm[ix]=lm;
    #pragma unroll
    for(int f=0;f<D/32;++f) pv[(size_t)ix*D+f*32+lane]=acc[f];
}

// Warp-per-Q-head exact partition merge (<<<Q, 32>>>): zero __syncthreads(), coalesced float4 loads.
__global__ void merge_exact(int count,const float* pm,const float* pv,float* mass,float* value,int* status,
                            const int32_t* step=nullptr,int scratch=0){
    const int lane=threadIdx.x, j=blockIdx.x;
    if(step){
        int bad=lane==0?(atomicAdd(status,0)!=0):0;
        if(__shfl_sync(FULL,bad,0))return;
        count=scratch?htrc_stream_capacity::partition(step[1],L,scratch).groups:(step[1]+L-1)/L;
    }
    float4* v4=reinterpret_cast<float4*>(value+(size_t)j*D);
    float4 acc0=v4[lane], acc1=v4[32+lane];
    float m=mass[j];
    for(int i=0;i<count;++i){
        const int row=i*Q+j;
        const float z=pm[row];
        if(z==-CUDART_INF_F)continue;
        float wa=0.f, wb=0.f;
        if(lane==0){
            const float x=fmaxf(m,z), a=expf(m-x), b=expf(z-x), den=a+b;
            const float nm=x+logf(den);
            wa=a/den; wb=b/den; m=nm;
            if(!isfinite(nm))fail(status);
        }
        wa=__shfl_sync(FULL,wa,0); wb=__shfl_sync(FULL,wb,0);
        const float4* p4=reinterpret_cast<const float4*>(pv+(size_t)row*D);
        const float4 pv0=p4[lane], pv1=p4[32+lane];
        acc0.x=fmaf(wa,acc0.x,wb*pv0.x); acc0.y=fmaf(wa,acc0.y,wb*pv0.y);
        acc0.z=fmaf(wa,acc0.z,wb*pv0.z); acc0.w=fmaf(wa,acc0.w,wb*pv0.w);
        acc1.x=fmaf(wa,acc1.x,wb*pv1.x); acc1.y=fmaf(wa,acc1.y,wb*pv1.y);
        acc1.z=fmaf(wa,acc1.z,wb*pv1.z); acc1.w=fmaf(wa,acc1.w,wb*pv1.w);
    }
    if(lane==0)mass[j]=m;
    v4[lane]=acc0; v4[32+lane]=acc1;
}
__global__ void validate_output(const float* mass,const float* value,int* status){
    int j=blockIdx.x,d=threadIdx.x;
    if(!isfinite(mass[j])||!isfinite(value[j*D+d]))fail(status);
}
__global__ void validate_graph_output(const float* mass,const float* value,int* status){
    if(atomicAdd(status,0)!=0)return;
    int j=blockIdx.x,d=threadIdx.x;
    if(!isfinite(mass[j])||!isfinite(value[j*D+d]))fail(status);
}
__global__ void graph_anchor(const float* q,float* a,const int* live,const int* status){
    if(*status||*live)return;
    int h=blockIdx.x,d=threadIdx.x;a[h*D+d]=q[h*G*D+d]/16.f;
}
__global__ void graph_advance(int* live,const int32_t* step,const int* status){
    if(*status==0)*live=step[1];
}
__global__ void publish_graph_output(const float* value,float* out,const int* status){
    if(*status==0){int i=blockIdx.x*D+threadIdx.x;out[i]=value[i];}
}
} // namespace

Forest::~Forest(){release();}
void Forest::release(){
    if(a_)cudaFree(a_);if(g_)cudaFree(g_);if(u_)cudaFree(u_);
    if(z_)cudaFree(z_);if(r_)cudaFree(r_);if(mass_)cudaFree(mass_);
    if(value_)cudaFree(value_);if(pm_)cudaFree(pm_);if(pv_)cudaFree(pv_);
    if(masks_)cudaFree(masks_);if(status_)cudaFree(status_);
    a_=g_=u_=z_=r_=mass_=value_=pm_=pv_=nullptr;masks_=nullptr;status_=nullptr;
    stream_pending_=false;
    ready_=planned_=false;capacity_=batch_=levels_=total_=closed_=0;bytes_=0;
}
cudaError_t Forest::outside_graph() const{
    cudaStreamCaptureStatus s;auto e=cudaStreamIsCapturing(stream_,&s);
    return e!=cudaSuccess?e:s!=cudaStreamCaptureStatusNone?cudaErrorStreamCaptureUnsupported:cudaSuccess;
}
cudaError_t Forest::clear_status(){return cudaMemsetAsync(status_,0,sizeof(int),stream_);}
cudaError_t Forest::checked(){
    int bad=0;auto e=cudaMemcpyAsync(&bad,status_,sizeof(int),cudaMemcpyDeviceToHost,stream_);
    if(e!=cudaSuccess)return e;e=cudaStreamSynchronize(stream_);
    return e!=cudaSuccess?e:bad?cudaErrorInvalidValue:cudaSuccess;
}
cudaError_t Forest::init(int capacity,int batch,size_t max_bytes,const float* anchors,cudaStream_t stream){
    if(ready_||capacity<1||capacity>1048576||batch<1||batch>(capacity+L-1)/L||!anchors)return cudaErrorInvalidValue;
    stream_=stream;auto e=outside_graph();if(e!=cudaSuccess)return e;
    capacity_=capacity;batch_=batch;int size=L;
    for(int n=capacity/L;n;n/=F){
        offsets_[levels_]=total_;sizes_[levels_++]=size;total_+=n;size*=F;
    }
    size_t nodes=(size_t)total_*H,rows=(size_t)batch*Q;
    bytes_=htrc_stream_capacity::fixed_bytes<L,F,H,Q,D>(capacity)
          +size_t(batch)*htrc_stream_capacity::bytes_per_partition<Q,D>();
    if(bytes_>max_bytes){release();return cudaErrorMemoryAllocation;}
#define ALLOC(ptr,n) do{if((n)>0&&(e=cudaMalloc(&(ptr),(size_t)(n)*sizeof(*(ptr))))!=cudaSuccess){release();return e;}}while(0)
    ALLOC(a_,H*D);ALLOC(g_,nodes*D);ALLOC(u_,nodes*D);ALLOC(z_,nodes);ALLOC(r_,nodes);
    ALLOC(mass_,Q);ALLOC(value_,Q*D);ALLOC(pm_,rows);ALLOC(pv_,rows*D);
    ALLOC(masks_,(capacity+L-1)/L);ALLOC(status_,1);
#undef ALLOC
    e=cudaMemcpyAsync(a_,anchors,H*D*sizeof(float),cudaMemcpyDeviceToDevice,stream_);
    if(e==cudaSuccess)e=cudaStreamSynchronize(stream_);
    if(e!=cudaSuccess){release();return e;}ready_=true;return cudaSuccess;
}
cudaError_t Forest::append(const __half* k,const __half* v,int first,int count){
    if(!ready_||planned_||first!=closed_||count<0||count>capacity_/L-closed_||(count&&(!k||!v)))return cudaErrorInvalidValue;
    if(!count)return cudaSuccess;auto e=outside_graph();if(e!=cudaSuccess)return e;
    if((e=clear_status())!=cudaSuccess)return e;
    leaves<<<dim3(count,H),D,0,stream_>>>(k,v,first,count,a_,g_,u_,z_,r_,status_);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    int next=closed_+count,div=F;
    for(int l=1;l<levels_;++l){
        int lo=closed_/div,hi=next/div;
        if(lo<hi){
            parents<<<dim3(hi-lo,H),D,0,stream_>>>(lo,offsets_[l-1],offsets_[l],g_,u_,z_,r_,status_);
            if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
        }div*=F;
    }
    e=checked();if(e==cudaSuccess)closed_=next;return e;
}
cudaError_t Forest::truncate(int n){
    if(!ready_||planned_||n<0||n>capacity_||n/L>closed_)return cudaErrorInvalidValue;
    closed_=n/L;return cudaSuccess;
}
cudaError_t Forest::plan(const float* q,const int32_t* ids,int ns,int tokens,float lam,float rho,bool force){
    if(!ready_||planned_||!q||!ids||ns<1||ns>tokens||tokens<1||tokens>capacity_||
       tokens/L>closed_||!std::isfinite(lam)||lam<0||!std::isfinite(rho)||rho<0)return cudaErrorInvalidValue;
    auto e=outside_graph();if(e!=cudaSuccess)return e;
    if((e=clear_status())!=cudaSuccess)return e;
    validate<<<1,D,0,stream_>>>(q,ids,ns,tokens,status_);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    if((e=checked())!=cudaSuccess)return e;
    if((e=cudaMemsetAsync(masks_,0,((tokens+L-1)/L)*sizeof(unsigned),stream_))!=cudaSuccess)return e;
    Geometry geo{};geo.levels=levels_;
    for(int i=0;i<levels_;++i){geo.offsets[i]=offsets_[i];geo.sizes[i]=sizes_[i];}
    plan_tree<<<Q,32,0,stream_>>>(geo,q,ids,ns,tokens,lam,rho,force,a_,g_,u_,z_,r_,masks_,mass_,value_,status_);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    if((e=checked())!=cudaSuccess)return e;
    tokens_=tokens;ns_=ns;lam_=lam;query_=q;ids_=ids;cursor_=0;planned_=true;return cudaSuccess;
}
cudaError_t Forest::exact(const Pages& p,int first,int count){
    if(!planned_||first!=cursor_||count<1||count>batch_||count>planned_leaves()-cursor_||
       !p.k||!p.v||!p.table||p.page_size<1||p.logical_pages<(tokens_+p.page_size-1)/p.page_size||p.physical_pages<1)
        return cudaErrorInvalidValue;
    auto e=outside_graph();if(e!=cudaSuccess)return e;
    exact_leaf<<<dim3(count,H),D,0,stream_>>>(p,first,tokens_,masks_,query_,ids_,ns_,lam_,pm_,pv_,status_);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    merge_exact<<<Q,32,0,stream_>>>(count,pm_,pv_,mass_,value_,status_);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    e=checked();if(e==cudaSuccess)cursor_+=count;return e;
}
cudaError_t Forest::finish(float* output){
    if(!planned_||cursor_!=planned_leaves()||!output)return cudaErrorInvalidValue;
    auto e=outside_graph();if(e!=cudaSuccess)return e;
    validate_output<<<Q,D,0,stream_>>>(mass_,value_,status_);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    if((e=checked())!=cudaSuccess)return e;
    e=cudaMemcpyAsync(output,value_,Q*D*sizeof(float),cudaMemcpyDeviceToDevice,stream_);
    if(e==cudaSuccess)e=cudaStreamSynchronize(stream_);
    if(e==cudaSuccess)planned_=false;return e;
}
cudaError_t Forest::enqueue_graph(const Pages& p,const float* q,const int32_t* ids,
                                       const int32_t* step,float lambda,float rho,bool force,
                                       float* out,int* status,int* live){
    if(!ready_||planned_||(live&&closed_!=0)||batch_!=(capacity_+L-1)/L||!q||!ids||!step||!out||!status||
       !p.k||!p.v||!p.table||p.page_size!=4||p.logical_pages<(capacity_+3)/4||p.physical_pages<1||
       !std::isfinite(lambda)||lambda<0||lambda>1||!std::isfinite(rho)||rho<0)
        return cudaErrorInvalidValue;
    auto e=cudaMemsetAsync(status,0,sizeof(int),stream_);if(e!=cudaSuccess)return e;
    e=cudaMemsetAsync(masks_,0,(size_t)batch_*sizeof(unsigned),stream_);if(e!=cudaSuccess)return e;
    Geometry geo{};geo.levels=levels_;
    for(int i=0;i<levels_;++i){geo.offsets[i]=offsets_[i];geo.sizes[i]=sizes_[i];}
    graph_validate<<<1,D,0,stream_>>>(q,ids,step,capacity_,closed_,status,live);
    if(live){
        graph_anchor<<<H,D,0,stream_>>>(q,a_,live,status);
        if(capacity_>=L)
            leaves<<<dim3(capacity_/L,H),D,0,stream_>>>(p.k,p.v,0,0,a_,g_,u_,z_,r_,status,p,step,live);
        for(int i=1;i<levels_;++i){
            const int pg=std::min(capacity_/sizes_[i], 64);
            parents<<<dim3(pg,H),D,0,stream_>>>(0,offsets_[i-1],offsets_[i],
                        g_,u_,z_,r_,status,sizes_[i],step,live);
        }
    }
    plan_tree<<<Q,32,0,stream_>>>(geo,q,ids,0,0,lambda,rho,force,a_,g_,u_,z_,r_,masks_,mass_,value_,status,step);
    exact_leaf<<<dim3(batch_,H),D,0,stream_>>>(p,0,0,masks_,q,ids,0,lambda,pm_,pv_,status,step);
    merge_exact<<<Q,32,0,stream_>>>(0,pm_,pv_,mass_,value_,status,step);
    validate_graph_output<<<Q,D,0,stream_>>>(mass_,value_,status);
    publish_graph_output<<<Q,D,0,stream_>>>(value_,out,status);
    if(live)graph_advance<<<1,1,0,stream_>>>(live,step,status);
    return cudaPeekAtLastError();
}
cudaError_t Forest::plan_stream(const htrc_stream_v2::Pages& p,const float* q,const int32_t* ids,
        const int32_t* step,float lambda,float rho,bool force,int* status,int* live,
        htrc_stream_v2::Demand& demand){
    demand={};
    if(!ready_||planned_||stream_pending_||closed_!=0||batch_<1||batch_>(capacity_+L-1)/L||
       !q||!ids||!step||!status||!live||!htrc_stream_v2::valid_view(p,capacity_)||
       !std::isfinite(lambda)||lambda<0||lambda>1||!std::isfinite(rho)||rho<0)
        return cudaErrorInvalidValue;
    // Failure after recording any part of the plan poisons the recording.
    // The engine discards it and retires the module/session.
    stream_pending_=true;stream_pages_=p;stream_q_=q;stream_ids_=ids;stream_step_=step;
    stream_status_=status;stream_live_=live;stream_lambda_=lambda;
    auto e=cudaMemsetAsync(status,0,sizeof(int),stream_);if(e!=cudaSuccess)return e;
    e=cudaMemsetAsync(masks_,0,size_t(htrc_stream_capacity::leaf_count(capacity_,L))*sizeof(unsigned),stream_);if(e!=cudaSuccess)return e;
    Geometry geo{};geo.levels=levels_;
    for(int i=0;i<levels_;++i){geo.offsets[i]=offsets_[i];geo.sizes[i]=sizes_[i];}
    graph_validate<<<1,D,0,stream_>>>(q,ids,step,capacity_,closed_,status,live);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    graph_anchor<<<H,D,0,stream_>>>(q,a_,live,status);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    if(capacity_>=L){
        const int lg=std::min(capacity_/L, 128);
        leaves_tier<<<dim3(lg,H),D,0,stream_>>>(p,a_,g_,u_,z_,r_,status,step,live);
        if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    }
    for(int i=1;i<levels_;++i){
        const int pg=std::min(capacity_/sizes_[i], 64);
        parents<<<dim3(pg,H),D,0,stream_>>>(0,offsets_[i-1],offsets_[i],
            g_,u_,z_,r_,status,sizes_[i],step,live);
        if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    }
    plan_tree<<<Q,32,0,stream_>>>(geo,q,ids,0,0,lambda,rho,force,a_,g_,u_,z_,r_,masks_,mass_,value_,status,step);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    demand={masks_,ids,step,status,htrc_stream_capacity::leaf_count(capacity_,L),L,capacity_,lambda};return cudaSuccess;
}
cudaError_t Forest::evaluate_stream(float* out){
    if(!stream_pending_||!out)return cudaErrorInvalidValue;
    auto status=stream_status_;auto step=stream_step_;cudaError_t e;
    exact_partition_tier<<<dim3(batch_,H),D,0,stream_>>>(stream_pages_,batch_,masks_,stream_q_,
        stream_ids_,stream_lambda_,pm_,pv_,status,step);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    merge_exact<<<Q,32,0,stream_>>>(0,pm_,pv_,mass_,value_,status,step,batch_);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    validate_graph_output<<<Q,D,0,stream_>>>(mass_,value_,status);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    publish_graph_output<<<Q,D,0,stream_>>>(value_,out,status);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    graph_advance<<<1,1,0,stream_>>>(stream_live_,step,status);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    stream_pending_=false;return cudaSuccess;
}
cudaError_t Forest::cancel(){
    if(!ready_)return cudaErrorInvalidValue;
    auto e=outside_graph();if(e!=cudaSuccess)return e;
    e=cudaStreamSynchronize(stream_);if(e==cudaSuccess)planned_=false;return e;
}
} // namespace htrc_attn
