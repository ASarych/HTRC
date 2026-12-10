#include "far_attention.cuh"
#include <algorithm>
#include <cmath>
#include <climits>
#include <math_constants.h>

namespace htrc_attn {
namespace {
constexpr unsigned FULL=0xffffffffu;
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
    int p=first+blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    if(live){
        if(__syncthreads_or(d==0 && atomicAdd(status,0)!=0))return;
        if(p<*live/size||p>=step[1]/size)return;
    }
    int node=(off+p)*H+h;
    __shared__ float weights[F],tmp[9];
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
// Traversal per Q head: depth-first stack bounded by 4 siblings per level.
// Roots are the base-four decomposition of the completed prefix.
__global__ void plan_tree(Geometry geo,const float* q,const int32_t* ids,int ns,int tokens,
                          float lam,float rho,bool force,const float* a,const float* g,
                          const float* u,const float* z,const float* r,unsigned* masks,
                          float* mass,float* value,int* status,const int32_t* step=nullptr){
    if(step){if(__syncthreads_or(threadIdx.x==0 && atomicAdd(status,0)!=0))return;tokens=step[1];ns=step[3];}
    int j=blockIdx.x,h=j/G,d=threadIdx.x;
    __shared__ int sl[MAX_LEVELS*F+F],si[MAX_LEVELS*F+F],sp,level,index,accept;
    __shared__ float tmp[9],dn,oldw,neww,merged;
    float delta=q[j*D+d]/16.f-a[h*D+d];
    float norm=reduce(delta*delta,tmp);
    if(d==0){dn=sqrtf(norm);sp=0;}
    __syncthreads();
    float acc=0,logmass=-CUDART_INF_F;
    for(int rootlevel=geo.levels-1;rootlevel>=0;--rootlevel){
        int size=geo.sizes[rootlevel],full=tokens/size;
        int begin=rootlevel==geo.levels-1?0:(tokens/(size*F))*F;
        for(int root=begin;root<full;++root){
            if(d==0){sl[0]=rootlevel;si[0]=root;sp=1;}
            __syncthreads();
            // Only lane 0 reads the mutable stack pointer. The collective vote
            // gives every thread the same loop decision before lane 0 can pop.
            while(__syncthreads_or(d==0 && sp!=0)){
                if(d==0){
                    --sp;level=sl[sp];index=si[sp];
                    int start=index*geo.sizes[level],end=start+geo.sizes[level];
                    int node=(geo.offsets[level]+index)*H+h;
                    bool hit=overlaps(ids,ns,start,end);
                    accept=lam>0&&!force&&!hit&&dn*r[node]<=rho;
                    if(!accept){
                        if(level==0){
                            if(lam>0||hit)atomicOr(masks+index,1u<<j);
                        }else if(lam>0||hit){
                            if(sp+F>MAX_LEVELS*F+F)fail(status);
                            else for(int c=F-1;c>=0;--c){sl[sp]=level-1;si[sp++]=index*F+c;}
                        }
                    }
                }
                __syncthreads();
                if(accept){
                    int node=(geo.offsets[level]+index)*H+h;
                    float dot=reduce(delta*g[(size_t)node*D+d],tmp);
                    float logz=z[node]+dot+logf(lam);
                    if(d==0){
                        float m=fmaxf(logmass,logz);
                        float x=expf(logmass-m),y=expf(logz-m),den=x+y;
                        merged=m+logf(den);oldw=x/den;neww=y/den;
                        if(!isfinite(merged))fail(status);
                    }
                    __syncthreads();
                    acc=oldw*acc+neww*u[(size_t)node*D+d];logmass=merged;
                }
                __syncthreads();
            }
        }
    }
    if(d==0&&tokens%L&&(lam>0||overlaps(ids,ns,tokens/L*L,tokens)))
        atomicOr(masks+tokens/L,1u<<j);
    if(d==0)mass[j]=logmass;
    value[j*D+d]=acc;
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
// Merge leaf tiles into persistent per-query accumulators.
__global__ void merge_exact(int count,const float* pm,const float* pv,float* mass,float* value,int* status,
                            const int32_t* step=nullptr){
    if(step){if(__syncthreads_or(threadIdx.x==0 && atomicAdd(status,0)!=0))return;count=(step[1]+L-1)/L;}
    int j=blockIdx.x,d=threadIdx.x;
    __shared__ float wa,wb,newmass;
    float acc=value[j*D+d],m=mass[j];
    // All threads must load the previous mass before lane 0 may overwrite it,
    // including the case where every tile is empty and the loop has no barriers.
    __syncthreads();
    for(int i=0;i<count;++i){
        int row=i*Q+j;float z=pm[row];
        if(z==-CUDART_INF_F)continue;
        if(d==0){
            float x=fmaxf(m,z),a=expf(m-x),b=expf(z-x),den=a+b;
            wa=a/den;wb=b/den;newmass=x+logf(den);
            if(!isfinite(newmass))fail(status);
        }
        __syncthreads();
        acc=wa*acc+wb*pv[(size_t)row*D+d];m=newmass;
        __syncthreads();
    }
    if(d==0)mass[j]=m;
    value[j*D+d]=acc;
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
    bytes_=(H*D+nodes*(2*D+2)+Q*(D+1)+rows*(D+1))*sizeof(float)
          +((capacity+L-1)/L)*sizeof(unsigned)+sizeof(int);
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
    plan_tree<<<Q,D,0,stream_>>>(geo,q,ids,ns,tokens,lam,rho,force,a_,g_,u_,z_,r_,masks_,mass_,value_,status_);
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
    merge_exact<<<Q,D,0,stream_>>>(count,pm_,pv_,mass_,value_,status_);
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
        for(int i=1;i<levels_;++i)
            parents<<<dim3(capacity_/sizes_[i],H),D,0,stream_>>>(0,offsets_[i-1],offsets_[i],
                        g_,u_,z_,r_,status,sizes_[i],step,live);
    }
    plan_tree<<<Q,D,0,stream_>>>(geo,q,ids,0,0,lambda,rho,force,a_,g_,u_,z_,r_,masks_,mass_,value_,status,step);
    exact_leaf<<<dim3(batch_,H),D,0,stream_>>>(p,0,0,masks_,q,ids,0,lambda,pm_,pv_,status,step);
    merge_exact<<<Q,D,0,stream_>>>(0,pm_,pv_,mass_,value_,status,step);
    validate_graph_output<<<Q,D,0,stream_>>>(mass_,value_,status);
    publish_graph_output<<<Q,D,0,stream_>>>(value_,out,status);
    if(live)graph_advance<<<1,1,0,stream_>>>(live,step,status);
    return cudaPeekAtLastError();
}
cudaError_t Forest::cancel(){
    if(!ready_)return cudaErrorInvalidValue;
    auto e=outside_graph();if(e!=cudaSuccess)return e;
    e=cudaStreamSynchronize(stream_);if(e==cudaSuccess)planned_=false;return e;
}
} // namespace htrc_attn
