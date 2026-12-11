#include "far_attention.cuh"
#include "tree_selector.hpp"
#ifdef HTRC_MOMENTS_NVFP4
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#endif
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <mutex>
#include <math_constants.h>

namespace htrc_attn {
namespace {
constexpr unsigned FULL=0xffffffffu;
constexpr int SL=2, SZ=L*F*F; // 1024 tokens per shard

// Shared process-wide transient scratch per device (all QSA layers execute serially
// on one stream). Supports dynamic Split-4 exact leaves (up to 512 opened leaves -> 2048 slots)
// and runtime 1M capacity without 10x VRAM duplication.
struct SharedScratch {
    std::mutex mu;
    int device=-1, capacity=0, refs=0;
    float *pm=nullptr, *pv=nullptr, *shard_mass=nullptr, *shard_value=nullptr;
    int *selected_ranks=nullptr, *opened_leaves=nullptr, *open_count=nullptr;
    unsigned long long* selected_bits=nullptr;
    unsigned* masks=nullptr;

    void free_all_locked(){
        if(pm)cudaFree(pm); if(pv)cudaFree(pv);
        if(shard_mass)cudaFree(shard_mass); if(shard_value)cudaFree(shard_value);
        if(selected_ranks)cudaFree(selected_ranks); if(selected_bits)cudaFree(selected_bits);
        if(masks)cudaFree(masks); if(opened_leaves)cudaFree(opened_leaves);
        if(open_count)cudaFree(open_count);
        pm=pv=shard_mass=shard_value=nullptr;
        selected_ranks=opened_leaves=open_count=nullptr;
        selected_bits=nullptr; masks=nullptr; capacity=0;
    }
    cudaError_t acquire(int dev, int cap){
        std::lock_guard<std::mutex> lk(mu);
        if(refs>0 && device!=dev) return cudaErrorInvalidDevice;
        device=dev;
        if(cap>capacity){
            free_all_locked();
            const int batch=(cap+L-1)/L;
            const int shards=(cap+SZ-1)/SZ;
            const int max_exact_slots=std::max(batch, 2048); // supports Split-4 when n_open <= 512!
            const size_t rows=(size_t)max_exact_slots*Q;
            cudaError_t e=cudaSuccess;
            #define SALLOC(ptr,n) do{if((e=cudaMalloc(&(ptr),(size_t)(n)*sizeof(*(ptr))))!=cudaSuccess){free_all_locked();return e;}}while(0)
            SALLOC(pm,rows); SALLOC(pv,rows*D);
            SALLOC(shard_mass,(size_t)shards*Q); SALLOC(shard_value,(size_t)shards*Q*D);
            SALLOC(selected_ranks,batch+1); SALLOC(selected_bits,batch);
            SALLOC(masks,batch); SALLOC(opened_leaves,batch); SALLOC(open_count,1);
            #undef SALLOC
            capacity=cap;
        }
        ++refs;
        return cudaSuccess;
    }
    void release(){
        std::lock_guard<std::mutex> lk(mu);
        if(--refs<=0){ refs=0; free_all_locked(); device=-1; }
    }
};
SharedScratch g_scratch;

__device__ __forceinline__ float load_sum(const SumT* p, size_t idx){
#ifdef HTRC_FP16_SUMMARY
    return __half2float(p[idx]);
#else
    return p[idx];
#endif
}
__device__ __forceinline__ void store_sum(SumT* p, size_t idx, float v){
#ifdef HTRC_FP16_SUMMARY
    p[idx]=__float2half_rn(v);
#else
    p[idx]=v;
#endif
}

#ifdef HTRC_MOMENTS_NVFP4
__device__ __forceinline__ float walsh_coef(int feature,int col){
    unsigned x=(unsigned)feature & (unsigned)(17*col+1);
    x^=x>>4; x^=x>>2; x^=x>>1;
    return (x&1u)?-0.0625f:0.0625f;
}
__device__ __forceinline__ float f8_to_f32(uint8_t raw){
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(raw,__NV_E4M3)));
}
__device__ __forceinline__ float fp4_to_f32(uint8_t nib){
    return __half2float(__half(__nv_cvt_fp4_to_halfraw(nib,__NV_E2M1)));
}
__device__ __forceinline__ float reduce_max(float x,float* tmp){
    for(int d=16;d;d>>=1)x=fmaxf(x,__shfl_down_sync(FULL,x,d));
    if(threadIdx.x%32==0)tmp[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x==0){float m=tmp[0];for(int i=1;i<8;++i)m=fmaxf(m,tmp[i]);tmp[8]=m;}
    __syncthreads();float out=tmp[8];__syncthreads();return out;
}
__device__ __forceinline__ void encode_j_row(const float (&jrow)[R],float gs,
                                             uint64_t* bits_dst,uint8_t* scale_dst){
    float amax=0.f;
    #pragma unroll
    for(int c=0;c<R;++c)amax=fmaxf(amax,fabsf(jrow[c]));
    uint8_t sc=__nv_cvt_float_to_fp8(amax/(6.f*gs),__NV_SATFINITE,__NV_E4M3);
    float step=f8_to_f32(sc)*gs;
    float inv=step>0.f?(1.f/step):0.f;
    uint64_t word=0ull;
    #pragma unroll
    for(int c=0;c<R;++c){
        uint64_t nib=(uint64_t)(__nv_cvt_float_to_fp4(jrow[c]*inv,__NV_E2M1,cudaRoundNearest)&15u);
        word|=nib<<(4*c);
    }
    *bits_dst=word;
    *scale_dst=sc;
}
#endif

__device__ __forceinline__ float warp_sum(float x){
    for(int off=16;off;off>>=1)x+=__shfl_down_sync(FULL,x,off);
    return __shfl_sync(FULL,x,0);
}
__device__ __forceinline__ float reduce_sum(float x,float* tmp){
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(FULL,x,d);
    if(threadIdx.x%32==0)tmp[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x==0){float s=0;for(int i=0;i<8;++i)s+=tmp[i];tmp[8]=s;}
    __syncthreads();float out=tmp[8];__syncthreads();return out;
}
__device__ __forceinline__ void fail(int* status){atomicExch(status,1);}

__global__ void prep_and_index(const float* q,const int32_t* ids,const int32_t* step,
                               int capacity,int* ranks,unsigned long long* bitmap,
                               unsigned* masks,int* open_count,int* status,const int* live){
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const int stride=gridDim.x*blockDim.x;
    const int n=step[1], ns=step[3];
    if(tid==0){
        *open_count=0;
        const int previous=live?*live:0;
        bool bad=(n<1||n>capacity||ns<1||ns>n||ns>2051||
                  (live&&(previous<0||(previous!=0&&n!=previous+1))));
        if(bad)fail(status);
    }
#ifdef HTRC_VALIDATE
    for(int i=tid;i<Q*D;i+=stride)if(!isfinite(q[i]))fail(status);
    for(int i=tid;i<ns;i+=stride)
        if(ids[i]<0||ids[i]>=n||(i&&ids[i]<=ids[i-1]))fail(status);
#else
    (void)q;
#endif
    const int leaf_cnt=(n+L-1)/L;
    for(int lf=tid;lf<=leaf_cnt;lf+=stride){
        if(lf<leaf_cnt)masks[lf]=0u;
        const int start=lf*L;
        int lo=0, hi=ns;
        while(lo<hi){int m=(lo+hi)>>1; if(ids[m]<start)lo=m+1; else hi=m;}
        ranks[lf]=lo;
        if(lf<leaf_cnt && start<n){
            unsigned long long bits=0ull;
            for(int i=lo;i<ns && ids[i]<start+L;++i)bits|=1ull<<(ids[i]-start);
            bitmap[lf]=bits;
        }
    }
}

__device__ __forceinline__ size_t leaf_offset(const Pages& p,int leaf,int t,int h,int d){
    const int token=leaf*L+t, page=p.table[token/p.page_size];
    if(page<0||page>=p.physical_pages)return ~(size_t)0;
    return (((size_t)page*H+h)*p.page_size+token%p.page_size)*D+d;
}

struct Geometry {int levels;int offsets[MAX_LEVELS];int sizes[MAX_LEVELS];};

#include "tree_selector_cuda.cuh"

__global__ void leaves(Pages pages,const float* q,float* a,
                       SumT* g,SumT* u,float* z,float* r,
#ifdef HTRC_MOMENTS_NVFP4
                       float* proj_m,float* cov_h,uint64_t* j_bits,uint8_t* j_scales,float* j_gscale,
#endif
                       int* status,const int32_t* step,const int* live){
    // Fast 1-instruction early exit on 63/64 steady-state decode tokens (~1.3us vs 13.5us conditional!)
    const int lv=*live;
    const int lo=lv/L, hi=step[1]/L;
    if(lv!=0 && lo>=hi)return;
    const int h=blockIdx.y, d=threadIdx.x;
    if(__syncthreads_or(d==0 && atomicAdd(status,0)!=0))return;
    if(lv==0 && blockIdx.x==0)a[h*D+d]=q[h*G*D+d]*0.0625f;
    if(lo>=hi)return;
    const float anchor_val=(lv==0)?(q[h*G*D+d]*0.0625f):a[h*D+d];

    __shared__ float tmp[9], logits[L], weights[L];
#ifdef HTRC_MOMENTS_NVFP4
    __shared__ float pk[L*R], pm_s[R];
#endif
    for(int local=lo+blockIdx.x; local<hi; local+=gridDim.x){
        const int node=local*H+h;
        float kk[L];
        for(int t=0;t<L;++t){
            const size_t ix=leaf_offset(pages,local,t,h,d);
            if(ix==~(size_t)0){if(d==0)fail(status);return;}
            const float kv=__half2float(pages.k[ix]);
            kk[t]=kv;
            float p=reduce_sum(kv*anchor_val,tmp);
            if(d==0)logits[t]=p;
#ifdef HTRC_MOMENTS_NVFP4
            #pragma unroll
            for(int c=0;c<R;++c){
                float pc=reduce_sum(kv*walsh_coef(d,c),tmp);
                if(d==0)pk[t*R+c]=pc;
            }
#endif
        }
        __syncthreads();
        if(d==0){
            float m=-CUDART_INF_F;for(int t=0;t<L;++t)m=fmaxf(m,logits[t]);
            float den=0.f;for(int t=0;t<L;++t){weights[t]=expf(logits[t]-m);den+=weights[t];}
            z[node]=m+logf(den);
            for(int t=0;t<L;++t)weights[t]/=den;
            if(!isfinite(z[node]))fail(status);
        }
        __syncthreads();
        float mean=0.f, val=0.f;
        for(int t=0;t<L;++t){
            const size_t ix=leaf_offset(pages,local,t,h,d);
            mean+=weights[t]*kk[t];
            val+=weights[t]*__half2float(pages.v[ix]);
        }
        store_sum(g,(size_t)node*D+d,mean);
        store_sum(u,(size_t)node*D+d,val);
        if(!isfinite(mean)||!isfinite(val))fail(status);
        float radius=0.f;
        for(int t=0;t<L;++t){
            float e=kk[t]-mean;
            float dist=reduce_sum(e*e,tmp);
            if(d==0)radius=fmaxf(radius,sqrtf(dist));
        }
        if(d==0)r[node]=radius;
#ifdef HTRC_MOMENTS_NVFP4
        if(d<R){
            float m=0.f;for(int t=0;t<L;++t)m+=weights[t]*pk[t*R+d];
            pm_s[d]=m; proj_m[(size_t)node*R+d]=m;
        }
        __syncthreads();
        {
            const int r0=d/R, c0=d%R;
            float hval=0.f;
            for(int t=0;t<L;++t)hval+=weights[t]*(pk[t*R+r0]-pm_s[r0])*(pk[t*R+c0]-pm_s[c0]);
            cov_h[(size_t)node*R*R+d]=hval;
        }
        float jrow[R]={};
        for(int t=0;t<L;++t){
            const size_t ix=leaf_offset(pages,local,t,h,d);
            const float wv=weights[t]*(__half2float(pages.v[ix])-val);
            #pragma unroll
            for(int c=0;c<R;++c)jrow[c]=fmaf(wv,pk[t*R+c]-pm_s[c],jrow[c]);
        }
        float row_amax=0.f;
        #pragma unroll
        for(int c=0;c<R;++c)row_amax=fmaxf(row_amax,fabsf(jrow[c]));
        float node_amax=reduce_max(row_amax,tmp);
        float gs=node_amax>0.f?(node_amax/(448.f*6.f)):1.f;
        if(d==0)j_gscale[node]=gs;
        encode_j_row(jrow,gs,j_bits+(size_t)node*D+d,j_scales+(size_t)node*D+d);
#endif
        __syncthreads();
    }
}

// Single 2-CTA kernel covering ALL parent levels (exits in ~0.8us on 255/256 tokens!).
__global__ void parents_all(Geometry geo,SumT* g,SumT* u,float* z,float* r,
#ifdef HTRC_MOMENTS_NVFP4
                            float* proj_m,float* cov_h,uint64_t* j_bits,uint8_t* j_scales,float* j_gscale,
#endif
                            int* status,const int32_t* step,const int* live){
    if(geo.levels<=1)return;
    const int lv=*live, n=step[1];
    if(lv/geo.sizes[1] >= n/geo.sizes[1])return; // immediate exit on 255/256 tokens!
    const int h=blockIdx.x, d=threadIdx.x;
    if(__syncthreads_or(d==0 && atomicAdd(status,0)!=0))return;
    __shared__ float weights[F], tmp[9];
#ifdef HTRC_MOMENTS_NVFP4
    __shared__ float pm_s[R], dm_s[F*R];
#endif
    for(int lvl=1;lvl<geo.levels;++lvl){
        const int size=geo.sizes[lvl];
        const int lo=lv/size, hi=n/size;
        if(lo>=hi)break;
        const int prev_off=geo.offsets[lvl-1], off=geo.offsets[lvl];
        for(int p=lo;p<hi;++p){
            const int node=(off+p)*H+h;
            if(d==0){
                float m=-CUDART_INF_F;
                for(int c=0;c<F;++c)m=fmaxf(m,z[(prev_off+p*F+c)*H+h]);
                float den=0.f;
                for(int c=0;c<F;++c){weights[c]=expf(z[(prev_off+p*F+c)*H+h]-m);den+=weights[c];}
                z[node]=m+logf(den);
                for(int c=0;c<F;++c)weights[c]/=den;
                if(!isfinite(z[node]))fail(status);
            }
            __syncthreads();
            float mg=0.f, mu=0.f;
            for(int c=0;c<F;++c){
                size_t i=(size_t)((prev_off+p*F+c)*H+h)*D+d;
                mg+=weights[c]*load_sum(g,i);
                mu+=weights[c]*load_sum(u,i);
            }
            store_sum(g,(size_t)node*D+d,mg);
            store_sum(u,(size_t)node*D+d,mu);
            if(!isfinite(mg)||!isfinite(mu))fail(status);
            float rad=0.f;
            for(int c=0;c<F;++c){
                int child=(prev_off+p*F+c)*H+h;
                float delta=load_sum(g,(size_t)child*D+d)-mg;
                float dist=reduce_sum(delta*delta,tmp);
                if(d==0)rad=fmaxf(rad,r[child]+sqrtf(dist));
            }
            if(d==0)r[node]=rad;
#ifdef HTRC_MOMENTS_NVFP4
            if(d<R){
                float m=0.f;for(int c=0;c<F;++c)m+=weights[c]*proj_m[(size_t)((prev_off+p*F+c)*H+h)*R+d];
                pm_s[d]=m; proj_m[(size_t)node*R+d]=m;
            }
            __syncthreads();
            if(d<F*R){
                int c=d/R, k=d%R, child=(prev_off+p*F+c)*H+h;
                dm_s[c*R+k]=proj_m[(size_t)child*R+k]-pm_s[k];
            }
            __syncthreads();
            {
                const int r0=d/R, c0=d%R;
                float hval=0.f;
                for(int c=0;c<F;++c){
                    int child=(prev_off+p*F+c)*H+h;
                    hval+=weights[c]*(cov_h[(size_t)child*R*R+d]+dm_s[c*R+r0]*dm_s[c*R+c0]);
                }
                cov_h[(size_t)node*R*R+d]=hval;
            }
            float jrow[R]={};
            for(int c=0;c<F;++c){
                const int child=(prev_off+p*F+c)*H+h;
                const float du=load_sum(u,(size_t)child*D+d)-mu;
                const uint64_t cw=j_bits[(size_t)child*D+d];
                const float cstep=f8_to_f32(j_scales[(size_t)child*D+d])*j_gscale[child];
                const float wc=weights[c];
                #pragma unroll
                for(int k=0;k<R;++k){
                    const float jck=fp4_to_f32((uint8_t)((cw>>(4*k))&15u))*cstep;
                    jrow[k]+=wc*(jck+du*dm_s[c*R+k]);
                }
            }
            float row_amax=0.f;
            #pragma unroll
            for(int k=0;k<R;++k)row_amax=fmaxf(row_amax,fabsf(jrow[k]));
            float node_amax=reduce_max(row_amax,tmp);
            float gs=node_amax>0.f?(node_amax/(448.f*6.f)):1.f;
            if(d==0)j_gscale[node]=gs;
            encode_j_row(jrow,gs,j_bits+(size_t)node*D+d,j_scales+(size_t)node*D+d);
#endif
            __syncthreads();
        }
    }
}

// Batch-4 vectorized GQA shard planner:
// Loads 4 accepted nodes per barrier with 128-bit float4/uint4 loads and computes
// 4-node block softmax (4x fewer barriers, 4x fewer logf/div, 4x-8x wider loads).
__global__ void plan_tree_gqa_v3(Geometry geo,const float* q,const int32_t* step,
                                 float lam,float rho,bool force,
                                 const float* a,const SumT* g,const SumT* u,
                                 const float* z,const float* r,
#ifdef HTRC_MOMENTS_NVFP4
                                 const float* cov_h,const uint64_t* j_bits,
                                 const uint8_t* j_scales,const float* j_gscale,
#endif
                                 const int* ranks,unsigned* masks,
                                 int* opened_leaves,int* open_count,
                                 float* shard_mass,float* shard_value,int* status){
    if(__syncthreads_or(threadIdx.x==0 && atomicAdd(status,0)!=0))return;
    const int tokens=step[1], ns=step[3];
    const int n_shards=(tokens+SZ-1)/SZ;
    const int h=blockIdx.x, d=threadIdx.x;
    const int j=d/32, lane=d%32, qhead=h*G+j;
    if(blockIdx.y>=n_shards)return;

    float delta[D/32];
    float dn2=0.f;
    #pragma unroll
    for(int f=0;f<D/32;++f){
        int ix=f*32+lane;
        float dv=q[qhead*D+ix]*0.0625f-a[h*D+ix];
        delta[f]=dv;
        dn2+=dv*dv;
    }
    const float dn=sqrtf(warp_sum(dn2));
    const float loglam=lam>0.f?logf(lam):0.f;

#ifdef HTRC_MOMENTS_NVFP4
    __shared__ float spdelta[G][R];
    #pragma unroll
    for(int c=0;c<R;++c){
        float pc=0.f;
        #pragma unroll
        for(int f=0;f<D/32;++f)pc+=delta[f]*walsh_coef(f*32+lane,c);
        pc=warp_sum(pc);
        if(lane==0)spdelta[j][c]=pc;
    }
    __shared__ float sg[D], su[D], sH[R*R], s_jgs;
    __shared__ uint64_t sj_bits[D];
    __shared__ uint8_t sj_scales[D];
#else
    __shared__ float sg[4][D], su[4][D];
#endif
    __shared__ uint32_t s_acc[G], s_open[G];
    __shared__ int s_upper[G], s_nodes[24], s_n_eval;
    __shared__ uint8_t s_tag[24];

    for(int shard=blockIdx.y; shard<n_shards; shard+=gridDim.y){
        const int origin=shard*SZ;
        int upper_node=-1;
        bool skip_shard=false;
        uint32_t acc_mask=0u, open_mask=0u;
#if HTRC_BUDGET>0
        uint32_t budget_mask=0u;
#endif

        for(int k=geo.levels-1;k>SL;--k){
            const int size=geo.sizes[k], idx=origin/size, start=idx*size, end=start+size;
            if(end>tokens)continue;
            const bool hit=ranks[start/L]!=ranks[end/L];
            const int node=(geo.offsets[k]+idx)*H+h;
            if(lam>0.f&&!force&&!hit&&dn*r[node]<=rho){
                if(origin==start)upper_node=node;
                else skip_shard=true;
                break;
            }
            if(lam==0.f&&!hit){skip_shard=true;break;}
        }

        if(!skip_shard && upper_node<0){
            const int leaf0=origin/L;
            bool accept_l2=false;
            if(geo.levels>2 && origin+SZ<=tokens){
                const int idx2=origin/SZ;
                const bool hit2=ranks[leaf0]!=ranks[leaf0+16];
                const int node2=(geo.offsets[2]+idx2)*H+h;
                if(lam>0.f&&!force&&!hit2&&dn*r[node2]<=rho){acc_mask|=(1u<<20);accept_l2=true;}
                else if(lam==0.f&&!hit2)accept_l2=true;
            }
            if(!accept_l2){
                for(int c1=0;c1<F;++c1){
                    const int l1_start=origin+c1*(L*F);
                    if(l1_start>=tokens)break;
                    const int l1_leaf=leaf0+c1*F;
                    bool done_l1=false;
                    if(geo.levels>1 && l1_start+L*F<=tokens){
                        const int idx1=l1_start/(L*F);
                        const bool hit1=ranks[l1_leaf]!=ranks[l1_leaf+F];
                        const int node1=(geo.offsets[1]+idx1)*H+h;
                        if(lam>0.f&&!force&&!hit1&&dn*r[node1]<=rho){acc_mask|=(1u<<(16+c1));done_l1=true;}
                        else if(lam==0.f&&!hit1)done_l1=true;
                    }
                    if(!done_l1){
                        for(int c0=0;c0<F;++c0){
                            const int bit=c1*F+c0, lf=leaf0+bit;
                            const int end0=(lf+1)*L;
                            if(end0>tokens)break;
                            const bool hit0=ranks[lf]!=ranks[lf+1];
                            const int node0=(geo.offsets[0]+lf)*H+h;
                            bool acc0=lam>0.f&&!force&&!hit0&&dn*r[node0]<=rho;
#if HTRC_BUDGET>0
                            if(!acc0&&lam>0.f&&!force&&hit0&&end0<=tokens-256&&dn*r[node0]<=rho){
                                int hits=ranks[lf+1]-ranks[lf];
                                if(hits<=HTRC_BUDGET){acc0=true;budget_mask|=(1u<<bit);}
                            }
#endif
                            if(acc0)acc_mask|=(1u<<bit);
                            else if(lam>0.f||hit0)open_mask|=(1u<<bit);
                        }
                    }
                }
            }
        }

        if(lane==0){
            s_acc[j]=acc_mask; s_open[j]=open_mask; s_upper[j]=upper_node;
            if(shard==tokens/SZ && (tokens%L)!=0 && (lam>0.f||ranks[tokens/L]<ns)){
                unsigned prev=atomicOr(masks+tokens/L,1u<<qhead);
                if(prev==0u){
                    int slot=atomicAdd(open_count,1);
                    opened_leaves[slot]=tokens/L;
                }
            }
        }
        __syncthreads();

        // Publish exact-leaf masks & build compact union eval list in parallel!
        const int leaf0=origin/L;
        if(d<16){
            const int lf=leaf0+d;
            if((lf+1)*L<=tokens){
                unsigned hm=0u;
                for(int w=0;w<G;++w)if(s_open[w]&(1u<<d))hm|=(1u<<w);
                if(hm){
                    unsigned prev=atomicOr(masks+lf,hm<<(h*G));
                    if(prev==0u){
                        int slot=atomicAdd(open_count,1);
                        opened_leaves[slot]=lf;
                    }
                }
            }
        }
        if(d==16){
            int ne=0;
            for(int w=0;w<G;++w){
                int un=s_upper[w];
                if(un<0)continue;
                bool dup=false;
                for(int p=0;p<w;++p)if(s_upper[p]==un){dup=true;break;}
                if(!dup){ s_nodes[ne]=un; s_tag[ne++]=255u; }
            }
            uint32_t ua=s_acc[0]|s_acc[1]|s_acc[2]|s_acc[3]|s_acc[4]|s_acc[5]|s_acc[6]|s_acc[7];
            while(ua){
                int bit=__ffs(ua)-1; ua&=ua-1u;
                int node=(bit<16)?(geo.offsets[0]+leaf0+bit)*H+h
                        :(bit<20)?(geo.offsets[1]+origin/(L*F)+(bit-16))*H+h
                                 :(geo.offsets[2]+origin/SZ)*H+h;
                s_nodes[ne]=node; s_tag[ne++]=(uint8_t)bit;
            }
            s_n_eval=ne;
        }
        __syncthreads();

        float acc[D/32]={};
        float logmass=-CUDART_INF_F;
        const int n_eval=s_n_eval;

#ifdef HTRC_MOMENTS_NVFP4
        for(int e=0;e<n_eval;++e){
            const int node=s_nodes[e];
            const uint8_t tag=s_tag[e];
            sg[d]=load_sum(g,(size_t)node*D+d);
            su[d]=load_sum(u,(size_t)node*D+d);
            sH[d]=cov_h[(size_t)node*R*R+d];
            sj_bits[d]=j_bits[(size_t)node*D+d];
            sj_scales[d]=j_scales[(size_t)node*D+d];
            if(d==0)s_jgs=j_gscale[node];
            __syncthreads();
            const bool mine=(tag==255u)?(upper_node==node):((acc_mask&(1u<<tag))!=0u);
            if(mine){
                float dot=0.f;
                #pragma unroll
                for(int f=0;f<D/32;++f)dot+=delta[f]*sg[f*32+lane];
                dot=warp_sum(dot);
                float hx=0.f;
                if(lane<R){
                    float s=0.f;
                    #pragma unroll
                    for(int c=0;c<R;++c)s+=sH[lane*R+c]*spdelta[j][c];
                    hx=spdelta[j][lane]*s;
                }
                float curv=0.5f*fminf(fmaxf(warp_sum(hx),0.f),4.f);
                float sl=loglam;
#if HTRC_BUDGET>0
                if(tag<16u && (budget_mask&(1u<<tag))){
                    int hits=ranks[leaf0+tag+1]-ranks[leaf0+tag];
                    sl=logf(lam+(1.f-lam)*hits/float(L));
                }
#endif
                float logz=z[node]+dot+curv+sl;
                float wa=0.f, wb=0.f;
                if(lane==0){
                    float m=fmaxf(logmass,logz);
                    float x=__expf(logmass-m), y=__expf(logz-m), den=x+y;
                    float nm=m+logf(den);
                    wa=x/den; wb=y/den; logmass=nm;
                    if(!isfinite(nm))fail(status);
                }
                wa=__shfl_sync(FULL,wa,0); wb=__shfl_sync(FULL,wb,0);
                const float node_gs=s_jgs;
                #pragma unroll
                for(int f=0;f<D/32;++f){
                    const int ix=f*32+lane;
                    const uint64_t word=sj_bits[ix];
                    const float step_j=f8_to_f32(sj_scales[ix])*node_gs;
                    float corr=0.f;
                    #pragma unroll
                    for(int c=0;c<R;++c)
                        corr=fmaf(fp4_to_f32((uint8_t)((word>>(4*c))&15u)),spdelta[j][c],corr);
                    acc[f]=wa*acc[f]+wb*(su[ix]+corr*step_j);
                }
            }
            __syncthreads();
        }
#else
        // Fast batch-4 128-bit vectorized load + 4-node block softmax!
        for(int base=0;base<n_eval;base+=4){
            const int cnt=min(4,n_eval-base);
#ifdef HTRC_FP16_SUMMARY
            const int half_id=d&127;
            const bool is_u=(d>=128);
            const int c_ld=half_id>>5, u4=half_id&31;
            if(c_ld<cnt){
                const int node=s_nodes[base+c_ld];
                const uint4 vec=reinterpret_cast<const uint4*>((is_u?u:g)+(size_t)node*D)[u4];
                const __half2* h2=reinterpret_cast<const __half2*>(&vec);
                float* dst=(is_u?&su[c_ld][0]:&sg[c_ld][0])+u4*8;
                #pragma unroll
                for(int uu=0;uu<4;++uu){
                    float2 f2=__half22float2(h2[uu]);
                    dst[uu*2]=f2.x; dst[uu*2+1]=f2.y;
                }
            }
#else
            const int c_ld=d>>6, f4=d&63;
            if(c_ld<cnt){
                const int node=s_nodes[base+c_ld];
                *reinterpret_cast<float4*>(&sg[c_ld][f4*4])=reinterpret_cast<const float4*>(g+(size_t)node*D)[f4];
                *reinterpret_cast<float4*>(&su[c_ld][f4*4])=reinterpret_cast<const float4*>(u+(size_t)node*D)[f4];
            }
#endif
            __syncthreads();

            float sc[4]={-CUDART_INF_F,-CUDART_INF_F,-CUDART_INF_F,-CUDART_INF_F};
            #pragma unroll
            for(int c=0;c<4;++c){
                if(c<cnt){
                    const int node=s_nodes[base+c];
                    const uint8_t tag=s_tag[base+c];
                    const bool mine=(tag==255u)?(upper_node==node):((acc_mask&(1u<<tag))!=0u);
                    if(mine){
                        float dot=0.f;
                        #pragma unroll
                        for(int f=0;f<D/32;++f)dot+=delta[f]*sg[c][f*32+lane];
                        for(int off=16;off;off>>=1)dot+=__shfl_down_sync(FULL,dot,off);
                        if(lane==0){
                            float sl=loglam;
#if HTRC_BUDGET>0
                            if(tag<16u && (budget_mask&(1u<<tag))){
                                int hits=ranks[leaf0+tag+1]-ranks[leaf0+tag];
                                sl=logf(lam+(1.f-lam)*hits/float(L));
                            }
#endif
                            sc[c]=z[node]+dot+sl;
                        }
                    }
                }
            }
            float wa=1.f, w0=0.f, w1=0.f, w2=0.f, w3=0.f;
            if(lane==0){
                float pmax=fmaxf(fmaxf(sc[0],sc[1]),fmaxf(sc[2],sc[3]));
                if(pmax>-CUDART_INF_F){
                    float mn=fmaxf(logmass,pmax);
                    float ea=(logmass>-CUDART_INF_F)?__expf(logmass-mn):0.f;
                    float e0=(sc[0]>-CUDART_INF_F)?__expf(sc[0]-mn):0.f;
                    float e1=(sc[1]>-CUDART_INF_F)?__expf(sc[1]-mn):0.f;
                    float e2=(sc[2]>-CUDART_INF_F)?__expf(sc[2]-mn):0.f;
                    float e3=(sc[3]>-CUDART_INF_F)?__expf(sc[3]-mn):0.f;
                    float den=ea+e0+e1+e2+e3;
                    float inv=1.f/den;
                    wa=ea*inv; w0=e0*inv; w1=e1*inv; w2=e2*inv; w3=e3*inv;
                    logmass=mn+logf(den);
                    if(!isfinite(logmass))fail(status);
                }
            }
            wa=__shfl_sync(FULL,wa,0);
            w0=__shfl_sync(FULL,w0,0); w1=__shfl_sync(FULL,w1,0);
            w2=__shfl_sync(FULL,w2,0); w3=__shfl_sync(FULL,w3,0);
            #pragma unroll
            for(int f=0;f<D/32;++f){
                const int ix=f*32+lane;
                float v=wa*acc[f];
                if(w0>0.f)v=fmaf(w0,su[0][ix],v);
                if(w1>0.f)v=fmaf(w1,su[1][ix],v);
                if(w2>0.f)v=fmaf(w2,su[2][ix],v);
                if(w3>0.f)v=fmaf(w3,su[3][ix],v);
                acc[f]=v;
            }
            __syncthreads();
        }
#endif

        const int out=shard*Q+qhead;
        if(lane==0)shard_mass[out]=logmass;
        const float lm_warp=__shfl_sync(FULL,logmass,0);
        if(lm_warp>-CUDART_INF_F){
            #pragma unroll
            for(int f=0;f<D/32;++f)shard_value[(size_t)out*D+f*32+lane]=acc[f];
        }
        __syncthreads();
    }
}

// Dynamic Split-4 (16-token chunks) double-buffered exact_leaf_split:
// - When n_open <= 512: splits every opened leaf into 4 parallel 16-token tasks (fills all 70 SMs!)
// - Software-pipelined double-buffered uint4 page loads: only 1 __syncthreads() per 4-token page!
__global__ void exact_leaf_split(Pages p,const unsigned* masks,
                                 const int* opened_leaves,const int* open_count,
                                 const float* q,float lam,
                                 float* pm,float* pv,int* status,const int32_t* step,
                                 const unsigned long long* bitmap){
    const int h=blockIdx.y, d=threadIdx.x;
    if(__syncthreads_or(d==0 && atomicAdd(status,0)!=0))return;
    const int n_open=*open_count;
    const int split=(n_open<=512)?4:1;
    const int n_tasks=n_open*split;
    if(blockIdx.x>=n_tasks)return;

    const int tokens=step[1];
    const int j=d/32, lane=d%32, qhead=h*G+j;
    float query[D/32];
    #pragma unroll
    for(int f=0;f<D/32;++f)query[f]=q[qhead*D+f*32+lane]*0.0625f;
    const float loglam=lam>0.f?logf(lam):0.f;
    const int pages_per_task=(split==4)?4:16;

    __shared__ float sk[2][4][D], sv[2][4][D];

    auto load_page_reg=[&](int pg_abs,int leaf_begin,int leaf_end,uint4& reg_vec,bool& is_fast,int& phys_out){
        const int t0=leaf_begin+pg_abs*4;
        const int pcnt=min(4,leaf_end-t0);
        const int lp=t0/4;
        const int phys=lp<p.logical_pages?p.table[lp]:-1;
        phys_out=phys;
        if(phys<0||phys>=p.physical_pages){if(d==0)fail(status);is_fast=false;return;}
        if(pcnt==4 && p.page_size==4){
            is_fast=true;
            const size_t base=(((size_t)phys*H+h)*4)*D;
            const int half_id=d&127;
            const bool is_v=(d>=128);
            reg_vec=reinterpret_cast<const uint4*>((is_v?p.v:p.k)+base)[half_id];
        }else{
            is_fast=false;
        }
    };

    auto store_page_smem=[&](int buf,int pg_abs,int leaf_begin,int leaf_end,const uint4& reg_vec,bool is_fast,int phys){
        if(is_fast){
            const int half_id=d&127;
            const bool is_v=(d>=128);
            const __half2* h2=reinterpret_cast<const __half2*>(&reg_vec);
            float* dst=(is_v?&sv[buf][0][0]:&sk[buf][0][0])+half_id*8;
            bool bad=false;
            #pragma unroll
            for(int uu=0;uu<4;++uu){
                float2 f2=__half22float2(h2[uu]);
                dst[uu*2]=f2.x; dst[uu*2+1]=f2.y;
                bad|=!isfinite(f2.x)||!isfinite(f2.y);
            }
            if(bad)fail(status);
        }else if(phys>=0 && phys<p.physical_pages){
            const int t0=leaf_begin+pg_abs*4;
            const int pcnt=min(4,leaf_end-t0);
            for(int c=0;c<pcnt;++c){
                const int tok=t0+c;
                const int lp_c=tok/p.page_size;
                const int phys_c=lp_c<p.logical_pages?p.table[lp_c]:-1;
                if(phys_c<0||phys_c>=p.physical_pages){if(d==0)fail(status);continue;}
                const size_t ix=(((size_t)phys_c*H+h)*p.page_size+tok%p.page_size)*D+d;
                float kf=__half2float(p.k[ix]), vf=__half2float(p.v[ix]);
                if(!isfinite(kf)||!isfinite(vf))fail(status);
                sk[buf][c][d]=kf; sv[buf][c][d]=vf;
            }
        }
    };

    for(int task=blockIdx.x; task<n_tasks; task+=gridDim.x){
        const int slot=(split==4)?(task>>2):task;
        const int chunk=(split==4)?(task&3):0;
        const int leaf=opened_leaves[slot];
        const int row=task*Q+qhead;
        const unsigned bits=(masks[leaf]>>(h*G))&255u;
        const int begin=leaf*L, end=min(tokens,begin+L);
        const int npages=(end-begin+3)/4;
        const int pg_begin=chunk*pages_per_task;
        const int pg_end=min(npages,pg_begin+pages_per_task);
        if(!bits || pg_begin>=pg_end){
            if(lane==0)pm[row]=-CUDART_INF_F;
            continue;
        }

        const unsigned long long packed=bitmap[leaf];
        int active_pgs[16];
        int n_ap=0;
        for(int pg=pg_begin;pg<pg_end;++pg){
            unsigned pbits=(unsigned)((packed>>(pg*4))&0xFu);
            if(lam>0.f || pbits!=0u)active_pgs[n_ap++]=pg;
        }
        if(n_ap==0){
            if(lane==0)pm[row]=-CUDART_INF_F;
            continue;
        }

        const bool active=(bits&(1u<<j))!=0;
        float accum[D/32]={};
        float lm=-CUDART_INF_F;

        // Prologue: load first active page into buffer 0
        uint4 cur_vec{}; bool cur_fast=false; int cur_phys=-1;
        load_page_reg(active_pgs[0],begin,end,cur_vec,cur_fast,cur_phys);
        store_page_smem(0,active_pgs[0],begin,end,cur_vec,cur_fast,cur_phys);
        __syncthreads();

        for(int k=0;k<n_ap;++k){
            const int cur=k&1, nxt=cur^1;
            const int pg=active_pgs[k];
            const int t0=begin+pg*4;
            const int pcnt=min(4,end-t0);
            const unsigned pbits=(unsigned)((packed>>(pg*4))&0xFu);

            // Issue next page global uint4 load into registers BEFORE computing current page!
            uint4 nxt_vec{}; bool nxt_fast=false; int nxt_phys=-1;
            if(k+1<n_ap)load_page_reg(active_pgs[k+1],begin,end,nxt_vec,nxt_fast,nxt_phys);

            if(active){
                float sc[4]={-CUDART_INF_F,-CUDART_INF_F,-CUDART_INF_F,-CUDART_INF_F};
                #pragma unroll
                for(int c=0;c<4;++c){
                    if(c<pcnt){
                        const bool sel=(pbits&(1u<<c))!=0u;
                        if(lam>0.f || sel){
                            float dot=0.f;
                            #pragma unroll
                            for(int f=0;f<D/32;++f)dot+=query[f]*sk[cur][c][f*32+lane];
                            for(int off=16;off;off>>=1)dot+=__shfl_down_sync(FULL,dot,off);
                            if(lane==0)sc[c]=dot+(sel?0.f:loglam);
                        }
                    }
                }
                float wa=1.f, w0=0.f, w1=0.f, w2=0.f, w3=0.f;
                if(lane==0){
                    float pmax=fmaxf(fmaxf(sc[0],sc[1]),fmaxf(sc[2],sc[3]));
                    if(pmax>-CUDART_INF_F){
                        float mn=fmaxf(lm,pmax);
                        float ea=(lm>-CUDART_INF_F)?__expf(lm-mn):0.f;
                        float e0=(sc[0]>-CUDART_INF_F)?__expf(sc[0]-mn):0.f;
                        float e1=(sc[1]>-CUDART_INF_F)?__expf(sc[1]-mn):0.f;
                        float e2=(sc[2]>-CUDART_INF_F)?__expf(sc[2]-mn):0.f;
                        float e3=(sc[3]>-CUDART_INF_F)?__expf(sc[3]-mn):0.f;
                        float den=ea+e0+e1+e2+e3;
                        float inv=1.f/den;
                        wa=ea*inv; w0=e0*inv; w1=e1*inv; w2=e2*inv; w3=e3*inv;
                        lm=mn+logf(den);
                        if(!isfinite(lm))fail(status);
                    }
                }
                wa=__shfl_sync(FULL,wa,0);
                w0=__shfl_sync(FULL,w0,0); w1=__shfl_sync(FULL,w1,0);
                w2=__shfl_sync(FULL,w2,0); w3=__shfl_sync(FULL,w3,0);
                #pragma unroll
                for(int f=0;f<D/32;++f){
                    const int ix=f*32+lane;
                    float v=wa*accum[f];
                    if(w0>0.f)v=fmaf(w0,sv[cur][0][ix],v);
                    if(w1>0.f)v=fmaf(w1,sv[cur][1][ix],v);
                    if(w2>0.f)v=fmaf(w2,sv[cur][2][ix],v);
                    if(w3>0.f)v=fmaf(w3,sv[cur][3][ix],v);
                    accum[f]=v;
                }
            }

            if(k+1<n_ap){
                store_page_smem(nxt,active_pgs[k+1],begin,end,nxt_vec,nxt_fast,nxt_phys);
                __syncthreads();
            }
        }

        if(lane==0)pm[row]=lm;
        if(active){
            #pragma unroll
            for(int f=0;f<D/32;++f)pv[(size_t)row*D+f*32+lane]=accum[f];
        }
        __syncthreads();
    }
}

// 64-CTA (16Q x 4D-chunks) 8-way row-parallel float4 reduction + direct publish!
// Fills 64/70 SMs on RTX 5070 Ti (vs 16/70 in v2), 128-bit coalesced float4 loads.
__global__ void reduce_and_publish_v3(const float* pm,const float* pv,const int* open_count,
                                      float* mass,float* out_dst,int* status,const int32_t* step,
                                      const float* sm,const float* sv){
    const int tid=threadIdx.x; // 0..127 (4 warps = 8 row-groups x 16 float4 lanes)
    if(__syncthreads_or(tid==0 && atomicAdd(status,0)!=0))return;
    const int n=step[1], j=blockIdx.x, chunk=blockIdx.y;
    const int shards=(n+SZ-1)/SZ;
    const int n_open=*open_count;
    const int split=(n_open<=512)?4:1;
    const int count=shards+n_open*split;

    __shared__ float wbuf[128], tmp[4], m_shared, total_shared;
    __shared__ float4 s_acc[8][16];

    // Pass 1: global peak log-mass
    float peak=-CUDART_INF_F;
    for(int i=tid;i<count;i+=128){
        int row=(i<shards?i:i-shards)*Q+j;
        peak=fmaxf(peak,i<shards?sm[row]:pm[row]);
    }
    for(int off=16;off;off>>=1)peak=fmaxf(peak,__shfl_down_sync(FULL,peak,off));
    if((tid&31)==0)tmp[tid>>5]=peak;
    __syncthreads();
    if(tid==0){
        float m=fmaxf(fmaxf(tmp[0],tmp[1]),fmaxf(tmp[2],tmp[3]));
        m_shared=m;
        if(!isfinite(m))fail(status);
    }
    if(__syncthreads_or(tid==0 && !isfinite(m_shared)))return;
    const float m=m_shared;

    // Pass 2: tiled weights + 8-way row-parallel float4 value accumulation
    const int f4=tid&15, rgrp=tid>>4; // f4 in 0..15 (64 floats), rgrp in 0..7
    const int col4=chunk*16+f4;
    float total_local=0.f;
    float4 acc4={0.f,0.f,0.f,0.f};

    for(int base=0;base<count;base+=128){
        const int idx=base+tid;
        float w=0.f;
        if(idx<count){
            int row=(idx<shards?idx:idx-shards)*Q+j;
            float z=idx<shards?sm[row]:pm[row];
            if(z>-CUDART_INF_F)w=__expf(z-m);
        }
        wbuf[tid]=w;
        total_local+=w;
        __syncthreads();
        const int tile_n=min(128,count-base);
        for(int k=rgrp;k<tile_n;k+=8){
            const float wk=wbuf[k];
            if(wk>0.f){
                const int idxk=base+k;
                const int row=(idxk<shards?idxk:idxk-shards)*Q+j;
                const float* src=(idxk<shards?sv:pv)+(size_t)row*D;
                const float4 v4=reinterpret_cast<const float4*>(src)[col4];
                acc4.x=fmaf(wk,v4.x,acc4.x);
                acc4.y=fmaf(wk,v4.y,acc4.y);
                acc4.z=fmaf(wk,v4.z,acc4.z);
                acc4.w=fmaf(wk,v4.w,acc4.w);
            }
        }
        __syncthreads();
    }

    // Reduce total_local across 128 threads + combine 8 row-groups
    for(int off=16;off;off>>=1)total_local+=__shfl_down_sync(FULL,total_local,off);
    if((tid&31)==0)tmp[tid>>5]=total_local;
    s_acc[rgrp][f4]=acc4;
    __syncthreads();
    if(tid==0){
        float tot=tmp[0]+tmp[1]+tmp[2]+tmp[3];
        total_shared=tot;
        float fm=m+logf(tot);
        if(!isfinite(fm)||tot<=0.f)fail(status);
        else if(chunk==0)mass[j]=fm;
    }
    __syncthreads();
    if(tid<16){
        const float tot=total_shared;
        if(!(tot>0.f)||!isfinite(tot))return;
        const float inv=1.f/tot;
        float4 sum={0.f,0.f,0.f,0.f};
        #pragma unroll
        for(int r=0;r<8;++r){
            float4 v=s_acc[r][tid];
            sum.x+=v.x; sum.y+=v.y; sum.z+=v.z; sum.w+=v.w;
        }
        sum.x*=inv; sum.y*=inv; sum.z*=inv; sum.w*=inv;
        if(!isfinite(sum.x)||!isfinite(sum.y)||!isfinite(sum.z)||!isfinite(sum.w)){
            fail(status);
            return;
        }
        reinterpret_cast<float4*>(out_dst+(size_t)j*D)[chunk*16+tid]=sum;
    }
}

__global__ void graph_advance(int* live,const int32_t* step,const int* status){
    if(*status==0)*live=step[1];
}
} // namespace

Forest::~Forest(){release();}
void Forest::release(){
    if(a_)cudaFree(a_);if(g_)cudaFree(g_);if(u_)cudaFree(u_);
    if(z_)cudaFree(z_);if(r_)cudaFree(r_);if(mass_)cudaFree(mass_);
#ifdef HTRC_MOMENTS_NVFP4
    if(proj_m_)cudaFree(proj_m_);if(cov_h_)cudaFree(cov_h_);
    if(j_bits_)cudaFree(j_bits_);if(j_scales_)cudaFree(j_scales_);if(j_gscale_)cudaFree(j_gscale_);
    proj_m_=cov_h_=j_gscale_=nullptr; j_bits_=nullptr; j_scales_=nullptr;
#endif
    if(scratch_ref_){g_scratch.release(); scratch_ref_=false;}
    if(tree_ids_)cudaFree(tree_ids_); if(tree_step_)cudaFree(tree_step_);
    tree_ids_=tree_step_=nullptr;
    a_=z_=r_=mass_=nullptr; g_=u_=nullptr;
    ready_=false;capacity_=batch_=levels_=total_=0;bytes_=0;
}
cudaError_t Forest::outside_graph() const{
    cudaStreamCaptureStatus s;auto e=cudaStreamIsCapturing(stream_,&s);
    return e!=cudaSuccess?e:s!=cudaStreamCaptureStatusNone?cudaErrorStreamCaptureUnsupported:cudaSuccess;
}
cudaError_t Forest::init(int capacity,int batch,size_t max_bytes,const float* anchors,cudaStream_t stream){
    if(ready_||capacity<1||capacity>MAX_CAPACITY||batch<1||batch>(capacity+L-1)/L||!anchors)return cudaErrorInvalidValue;
    stream_=stream; auto e=outside_graph(); if(e!=cudaSuccess)return e;
    e=cudaGetDevice(&device_); if(e!=cudaSuccess)return e;
    capacity_=capacity; batch_=batch; int size=L;
    for(int n=capacity/L;n;n/=F){
        offsets_[levels_]=total_;sizes_[levels_++]=size;total_+=n;size*=F;
    }
    const size_t nodes=(size_t)total_*H;
    bytes_=(H*D+nodes*2+Q)*sizeof(float)+nodes*2*D*sizeof(SumT);
#ifdef HTRC_MOMENTS_NVFP4
    bytes_+=nodes*(R+R*R+1)*sizeof(float)+nodes*D*(sizeof(uint64_t)+sizeof(uint8_t));
#endif
    bytes_+=(htrc_tree::B+4)*sizeof(int32_t);
    if(bytes_>max_bytes){release();return cudaErrorMemoryAllocation;}
    if((e=g_scratch.acquire(device_,capacity_))!=cudaSuccess){release();return e;}
    scratch_ref_=true;
#define ALLOC(ptr,n) do{if((n)>0&&(e=cudaMalloc(&(ptr),(size_t)(n)*sizeof(*(ptr))))!=cudaSuccess){release();return e;}}while(0)
    ALLOC(tree_ids_,htrc_tree::B); ALLOC(tree_step_,4);
    ALLOC(a_,H*D);ALLOC(g_,nodes*D);ALLOC(u_,nodes*D);ALLOC(z_,nodes);ALLOC(r_,nodes);ALLOC(mass_,Q);
#ifdef HTRC_MOMENTS_NVFP4
    ALLOC(proj_m_,nodes*R);ALLOC(cov_h_,nodes*R*R);
    ALLOC(j_bits_,nodes*D);ALLOC(j_scales_,nodes*D);ALLOC(j_gscale_,nodes);
#endif
#undef ALLOC
    e=cudaMemcpyAsync(a_,anchors,H*D*sizeof(float),cudaMemcpyDeviceToDevice,stream_);
    if(e==cudaSuccess)e=cudaStreamSynchronize(stream_);
    if(e!=cudaSuccess){release();return e;}
    ready_=true; return cudaSuccess;
}

cudaError_t Forest::enqueue_graph(const Pages& p,const float* q,const int32_t* ids,
                                  const int32_t* step,float lambda,float rho,bool force,
                                  float* out,int* status,int* live,bool tree_selector){
    if(!ready_||!live||batch_!=(capacity_+L-1)/L||!q||(!tree_selector&&!ids)||!step||!out||!status||
       !p.k||!p.v||!p.table||p.page_size!=4||p.logical_pages<(capacity_+3)/4||p.physical_pages<1||
       !std::isfinite(lambda)||lambda<0||lambda>1||!std::isfinite(rho)||rho<0)
        return cudaErrorInvalidValue;

    auto e=cudaMemsetAsync(status,0,sizeof(int),stream_);
    if(e!=cudaSuccess)return e;

    Geometry geo{}; geo.levels=levels_;
    for(int i=0;i<levels_;++i){geo.offsets[i]=offsets_[i];geo.sizes[i]=sizes_[i];}

    // Direct lightweight upkeep (1.3us leaves + 0.8us parents_all early-exit on 63/64 steps)
    // avoids SM 12.0 CUDA Graph conditional node ~13us front-end stall!
    const int prep_blocks=std::min((batch_+1+127)/128, 128);
    if(!tree_selector) prep_and_index<<<prep_blocks,128,0,stream_>>>(q,ids,step,capacity_,
        g_scratch.selected_ranks,g_scratch.selected_bits,g_scratch.masks,
        g_scratch.open_count,status,live);

    if(capacity_>=L){
        const int leaf_grid=std::min(std::max(1,capacity_/L), 128);
        leaves<<<dim3(leaf_grid,H),D,0,stream_>>>(p,q,a_,g_,u_,z_,r_,
#ifdef HTRC_MOMENTS_NVFP4
            proj_m_,cov_h_,j_bits_,j_scales_,j_gscale_,
#endif
            status,step,live);
        if(levels_>1){
            parents_all<<<H,D,0,stream_>>>(geo,g_,u_,z_,r_,
#ifdef HTRC_MOMENTS_NVFP4
                proj_m_,cov_h_,j_bits_,j_scales_,j_gscale_,
#endif
                status,step,live);
        }
    }

    if(tree_selector){
        tree_select_512<<<1,D,0,stream_>>>(geo,g_,r_,q,step,capacity_,tree_ids_,tree_step_,status);
        step=tree_step_;ids=tree_ids_;
        prep_and_index<<<prep_blocks,128,0,stream_>>>(q,ids,step,capacity_,
            g_scratch.selected_ranks,g_scratch.selected_bits,g_scratch.masks,
            g_scratch.open_count,status,live);
    }

    const int max_shards=(capacity_+SZ-1)/SZ;
    const int shard_grid=std::min(max_shards, 128);
    plan_tree_gqa_v3<<<dim3(H,shard_grid),D,0,stream_>>>(geo,q,step,lambda,rho,force,
        a_,g_,u_,z_,r_,
#ifdef HTRC_MOMENTS_NVFP4
        cov_h_,j_bits_,j_scales_,j_gscale_,
#endif
        g_scratch.selected_ranks,g_scratch.masks,g_scratch.opened_leaves,g_scratch.open_count,
        g_scratch.shard_mass,g_scratch.shard_value,status);

    // 256 x 2 = 512 persistent CTAs -> fills all 70 SMs even with Split-4 on 8 opened leaves!
    const int exact_grid=std::min(std::max(batch_*4, 64), 256);
    exact_leaf_split<<<dim3(exact_grid,H),D,0,stream_>>>(p,g_scratch.masks,
        g_scratch.opened_leaves,g_scratch.open_count,q,lambda,
        g_scratch.pm,g_scratch.pv,status,step,g_scratch.selected_bits);

    reduce_and_publish_v3<<<dim3(Q,4),128,0,stream_>>>(g_scratch.pm,g_scratch.pv,g_scratch.open_count,
        mass_,out,status,step,g_scratch.shard_mass,g_scratch.shard_value);
    graph_advance<<<1,1,0,stream_>>>(live,step,status);
    return cudaPeekAtLastError();
}
} // namespace htrc_attn
