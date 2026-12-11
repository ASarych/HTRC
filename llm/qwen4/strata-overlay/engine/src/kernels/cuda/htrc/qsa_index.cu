#include "qsa_index.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cfloat>
#include <math_constants.h>

namespace htrc_qsa {
namespace {
constexpr unsigned mask=0xffffffffu;
constexpr int threads=128, warps=threads/32;

// All operations used for the geometric bound round upwards. The stored
// center itself can be rounded arbitrarily: the radius encloses the stored center.
__device__ float sum_up(float x) {
    for(int d=16;d;d>>=1) x=__fadd_ru(x,__shfl_xor_sync(mask,x,d));
    return x;
}
__device__ float dist_up(const float* a,const float* b,int lane) {
    float x=0;
    for(int i=lane*4;i<lane*4+4;++i){
        float d=fmaxf(__fsub_ru(a[i],b[i]),__fsub_ru(b[i],a[i]));
        x=__fadd_ru(x,__fmul_ru(d,d));
    }
    return __fsqrt_ru(sum_up(x));
}

// One warp per newly completed node; no reads of open nodes.
__global__ void build_nodes(const float* src,const float* child_r,int child_count,
                            int begin,int end,float* centers,float* radii) {
    int j=begin+(int)blockIdx.x*warps+threadIdx.x/32;
    int lane=threadIdx.x%32;
    if(j>=end)return;
    float* c=centers+(size_t)j*dim;
    const float* x=src+(size_t)j*child_count*dim;
    bool bad=false;
    for(int i=lane*4;i<lane*4+4;++i){
        float z=0;
        for(int a=0;a<child_count;++a){
            float v=x[a*dim+i];
            if(!isfinite(v)||fabsf(v)>1e6f){bad=true;v=0;}
            z+=v;
        }
        c[i]=z/child_count;
    }
    __syncwarp(mask);
    bool bad_node=__any_sync(mask,bad);
    float r=0;
    if(!bad_node){
        for(int a=0;a<child_count;++a){
            float cr=child_r?child_r[(size_t)j*child_count+a]:0.f;
            if(!isfinite(cr)){r=CUDART_INF_F;break;}
            r=fmaxf(r,__fadd_ru(cr,dist_up(c,x+a*dim,lane)));
        }
    }else r=CUDART_INF_F;
    if(lane==0)radii[j]=r;
}

// Preserve Strata's native warp score expression (qsa_select.cu, pinned
// upstream). Build flags, contraction, denorm handling and ordering still
// require native bitwise comparison. No --use_fast_math.
__device__ float native_score(const float* q,const float* k,int lane){
    const float4 k4=*reinterpret_cast<const float4*>(k+lane*4);
    float score=0;
    for(int h=0;h<heads;++h){
        const float4 q4=*reinterpret_cast<const float4*>(q+h*dim+lane*4);
        float d=k4.x*q4.x+k4.y*q4.y+k4.z*q4.z+k4.w*q4.w;
        for(int o=16;o;o>>=1)d+=__shfl_xor_sync(mask,d,o);
        score+=d>0.f?d:0.f;
    }
    return score;
}

__global__ void seed_scores(const float* keys,const float* q,int n,int ns,float* out){
    int j=(int)blockIdx.x*warps+threadIdx.x/32,lane=threadIdx.x%32;
    if(j>=ns)return;
    int i=(int)((int64_t)j*n/ns);
    float s=native_score(q,keys+(size_t)i*dim,lane);
    if(lane==0)out[j]=s;
}

// The kth sampled full-group score is a LOWER bound for the weighted
// cell cutoff: each sampled group contributes four cells. Use ceil(width/4)
// full groups, so no assumption about the tail's dominance is necessary.
// A positive IEEE float's unsigned bits are ordered numerically.
__global__ void seed_cutoff(const float* seed,int ns,int need,const float* q,float* cut){
    __shared__ unsigned hist[256], prefix;
    __shared__ int rank,bad;
    int t=threadIdx.x;
    if(t==0){prefix=0;rank=need;bad=(need<1||need>ns);}
    __syncthreads();
    for(int i=t;i<heads*dim;i+=blockDim.x)
        if(!isfinite(q[i])||fabsf(q[i])>1e6f)atomicExch(&bad,1);
    for(int i=t;i<ns;i+=blockDim.x)
        if(!isfinite(seed[i])||seed[i]<0.f)atomicExch(&bad,1);
    __syncthreads();
    if(bad){if(t==0)*cut=-CUDART_INF_F;return;}
    for(int shift=24;shift>=0;shift-=8){
        hist[t]=0;__syncthreads();
        unsigned hi=shift==24?0u:(0xffffffffu<<(shift+8));
        for(int i=t;i<ns;i+=blockDim.x){
            unsigned bits=__float_as_uint(seed[i]+0.f);
            if((bits&hi)==prefix)atomicAdd(hist+((bits>>shift)&255u),1u);
        }
        __syncthreads();
        if(t==0){
            int d=255;
            while(d>0&&rank>(int)hist[d]){rank-=hist[d];--d;}
            prefix|=(unsigned)d<<shift;
        }
        __syncthreads();
    }
    if(t==0)*cut=__uint_as_float(prefix);
}

// A conservative sphere upper bound for the native FP32 ReLU head sum.
// For a finite bounded query, the exact dot is <= q.c + ||q|| r.
// sum |q_i k_i| <= sum |q_i c_i| + ||q|| r. Allow a deliberately
// generous 64*FLT_EPSILON per dot and final sum (native dot has a short
// multiply/add chain plus 5 shuffle stages). The absolute floor covers
// subnormal rounding/flush; invalid nodes never prune. This still needs
// verification against the actual native compilation and test vectors.
__device__ float score_bound(const float* q,const float* c,float r,int lane){
    if(!isfinite(r))return CUDART_INF_F;
    float sum=0;
    constexpr float eps=64.f*FLT_EPSILON;
    for(int h=0;h<heads;++h){
        float dot=0,absdot=0,norm2=0;
        for(int i=lane*4;i<lane*4+4;++i){
            float a=q[h*dim+i],b=c[i];
            dot=__fadd_ru(dot,__fmul_ru(a,b));
            absdot=__fadd_ru(absdot,__fmul_ru(fabsf(a),fabsf(b)));
            norm2=__fadd_ru(norm2,__fmul_ru(a,a));
        }
        dot=sum_up(dot);absdot=sum_up(absdot);norm2=sum_up(norm2);
        float slack=__fmul_ru(__fsqrt_ru(norm2),r);
        float err=__fadd_ru(__fmul_ru(eps,__fadd_ru(absdot,slack)),1e-30f);
        float upper=__fadd_ru(__fadd_ru(dot,slack),err);
        sum=__fadd_ru(sum,fmaxf(upper,0.f));
    }
    return __fadd_ru(sum,__fadd_ru(__fmul_ru(sum,eps),1e-30f));
}

// Completed nodes at a level either have a completed parent or are roots
// of the current prefix's forest. Open parent nodes must never gate roots.
__global__ void mark_nodes(const float* c,const float* r,int n,const int* parent,
                           int parent_n,const float* q,const float* cut,int* live){
    int j=(int)blockIdx.x*warps+threadIdx.x/32,lane=threadIdx.x%32;
    if(j>=n)return;
    if(parent&&j/4<parent_n&&!parent[j/4]){if(lane==0)live[j]=0;return;}
    float threshold=*cut;
    bool keep=true;
    if(isfinite(threshold)){
        float upper=score_bound(q,c+(size_t)j*dim,r[j],lane);
        // Strictly below only; ties must survive to native radix selection.
        keep=!isfinite(upper)||upper>=threshold;
    }
    if(lane==0)live[j]=keep?1:0;
}

__global__ void final_scores(const float* keys,const float* dead,const float* q,
                             int n,int tail,const int* live,bool dense,float* out){
    int j=(int)blockIdx.x*warps+threadIdx.x/32,lane=threadIdx.x%32;
    if(j>n)return;
    if(j<n&&!dense&&j/leaf<n/leaf&&!live[j/leaf]){
        if(lane==0)out[j]=-CUDART_INF_F;
        return;
    }
    float s=native_score(q,j==n?dead:keys+(size_t)j*dim,lane);
    if(lane==0)out[j]=s+(j==n&&tail?1e9f:0.f);
}

int grid(int n){return (n+warps-1)/warps;}
cudaError_t launched(){return cudaPeekAtLastError();}
bool aligned16(const void* p){return p&&(reinterpret_cast<uintptr_t>(p)%16==0);}
} // namespace

Index::~Index(){release();}
void Index::release(){
    // Caller must destroy on the same CUDA device, after all borrowers are done.
    if(centers_)cudaFree(centers_);
    if(radii_)cudaFree(radii_);
    if(live_)cudaFree(live_);
    if(seeds_)cudaFree(seeds_);
    if(cut_)cudaFree(cut_);
    centers_=radii_=seeds_=cut_=nullptr;live_=nullptr;keys_=nullptr;
    ready_=false;capacity_=groups_=levels_=total_=0;bytes_=0;
}
cudaError_t Index::init(int capacity,std::size_t max_bytes,cudaStream_t stream){
    if(ready_||capacity<1||capacity>(INT_MAX-4)/4)return cudaErrorInvalidValue;
    stream_=stream;capacity_=capacity;int s=leaf;
    for(int n=capacity/leaf;n;n/=fanout){
        if(levels_==max_levels){release();return cudaErrorInvalidValue;}
        offset_[levels_]=total_;size_[levels_++]=s;total_+=n;
        if(n>=fanout)s*=fanout;
    }
    bytes_=(size_t)total_*(dim+1)*sizeof(float)+(size_t)total_*sizeof(int)
           +(seed_limit+1)*sizeof(float);
    if(bytes_>max_bytes){release();return cudaErrorMemoryAllocation;}
    cudaError_t e=cudaSuccess;
    if(total_){
        if((e=cudaMalloc(&centers_,(size_t)total_*dim*sizeof(float)))!=cudaSuccess||
           (e=cudaMalloc(&radii_,(size_t)total_*sizeof(float)))!=cudaSuccess||
           (e=cudaMalloc(&live_,(size_t)total_*sizeof(int)))!=cudaSuccess){
            release();return e;
        }
    }
    if((e=cudaMalloc(&seeds_,seed_limit*sizeof(float)))!=cudaSuccess||
       (e=cudaMalloc(&cut_,sizeof(float)))!=cudaSuccess){release();return e;}
    ready_=true;return cudaSuccess;
}
cudaError_t Index::reset(){
    if(!ready_)return cudaErrorInvalidValue;
    groups_=0;keys_=nullptr;return cudaSuccess;
}
cudaError_t Index::truncate(int accepted){
    if(!ready_||accepted<0||accepted>groups_)return cudaErrorInvalidValue;
    groups_=accepted;return cudaSuccess;
}
cudaError_t Index::update(const float* pooled,int completed){
    if(!ready_||!aligned16(pooled)||(keys_&&keys_!=pooled)||completed<groups_||completed>capacity_)
        return cudaErrorInvalidValue;
    for(int l=0;l<levels_;++l){
        int lo=groups_/size_[l],hi=completed/size_[l];
        if(lo==hi)break;
        int off=offset_[l],prev=l?offset_[l-1]:0;
        const float* src=l?centers_+(size_t)prev*dim:pooled;
        const float* r=l?radii_+prev:nullptr;
        build_nodes<<<grid(hi-lo),threads,0,stream_>>>(src,r,l?fanout:leaf,lo,hi,
                                                      centers_+(size_t)off*dim,radii_+off);
        auto e=launched();if(e!=cudaSuccess)return e;
    }
    keys_=pooled;groups_=completed;return cudaSuccess;
}
cudaError_t Index::score(const float* q,const float* dead,int tokens,int width,
                         float* scores,int score_capacity,bool dense){
    if(!ready_||!keys_||!aligned16(q)||!aligned16(dead)||!scores||tokens<1||
       width!=std::min(tokens,2051)||tokens/4>groups_||tokens/4>=score_capacity)
        return cudaErrorInvalidValue;
    int n=tokens/4,tail=tokens%4,ns=std::min(n,seed_limit),need=(width+3)/4;
    dense=dense||n<leaf||tokens<=width||ns<need;
    if(!dense){
        seed_scores<<<grid(ns),threads,0,stream_>>>(keys_,q,n,ns,seeds_);
        auto e=launched();if(e!=cudaSuccess)return e;
        seed_cutoff<<<1,256,0,stream_>>>(seeds_,ns,need,q,cut_);
        e=launched();if(e!=cudaSuccess)return e;
        for(int l=levels_-1;l>=0;--l){
            int count=n/size_[l];if(!count)continue;
            int off=offset_[l];
            const int* parent=l+1<levels_?live_+offset_[l+1]:nullptr;
            int parent_n=l+1<levels_?n/size_[l+1]:0;
            mark_nodes<<<grid(count),threads,0,stream_>>>(centers_+(size_t)off*dim,radii_+off,
                                                count,parent,parent_n,q,cut_,live_+off);
            e=launched();if(e!=cudaSuccess)return e;
        }
    }
    final_scores<<<grid(n+1),threads,0,stream_>>>(keys_,dead,q,n,tail,live_,dense,scores);
    return launched();
}
} // namespace htrc_qsa
