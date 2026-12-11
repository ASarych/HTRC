// GPU parity test against Strata's own weighted-cell selector.
// Run only on CUDA. Failure is nonzero; no CPU substitute.
#include "qsa_index.cuh"
#include "strata/kernels/qsa_select.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::kernels;
#define CUDA(x) do { auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));return 2;} }while(0)
int main(){
    constexpr int capacity=8192, D=128, cap=2051, stride=capacity+1;
    const auto shape=qsa_real_shapes();
    if(shape.n_head!=16||shape.n_head_kv!=2||shape.idx_dim!=D||
       shape.idx_n_head!=4||shape.idx_block!=4||shape.idx_top_k!=2048)return 3;
    cudaStream_t stream; CUDA(cudaStreamCreate(&stream));
    float *keys,*q,*dead,*native,*tree; int32_t *step,*a,*b;
    CUDA(cudaMalloc(&keys,capacity*D*sizeof(float)));
    CUDA(cudaMalloc(&q,4*D*sizeof(float))); CUDA(cudaMalloc(&dead,D*sizeof(float)));
    CUDA(cudaMalloc(&native,stride*sizeof(float))); CUDA(cudaMalloc(&tree,stride*sizeof(float)));
    CUDA(cudaMalloc(&step,4*sizeof(int32_t))); CUDA(cudaMalloc(&a,cap*sizeof(int32_t))); CUDA(cudaMalloc(&b,cap*sizeof(int32_t)));
    int cases=0; std::mt19937 rng(19); std::normal_distribution<float> normal(0.f,1.f);
    std::vector<float> hk(capacity*D),hq(4*D),hd(D),sn(stride),st(stride);
    std::vector<int32_t> ha(cap),hb(cap);
    {
      htrc_qsa::Index index;
      CUDA(index.init(capacity,64ull*1024*1024,stream));
      for(int pattern=0;pattern<3;++pattern){
        CUDA(index.reset());
        for(auto& x:hk)x=pattern==1?0.f:normal(rng);
        for(auto& x:hq)x=pattern==1?0.f:normal(rng);
        for(auto& x:hd)x=pattern==1?0.f:normal(rng);
        if(pattern==2){
            std::fill(hk.begin(),hk.end(),0.f);std::fill(hq.begin(),hq.end(),0.f);
            for(int j=0;j<capacity;++j)hk[j*D]=j<1024?10.f:-10.f;
            for(int h=0;h<4;++h)hq[h*D]=1.f;
        }
        CUDA(cudaMemcpyAsync(keys,hk.data(),hk.size()*4,cudaMemcpyHostToDevice,stream));
        CUDA(cudaMemcpyAsync(q,hq.data(),hq.size()*4,cudaMemcpyHostToDevice,stream));
        CUDA(cudaMemcpyAsync(dead,hd.data(),hd.size()*4,cudaMemcpyHostToDevice,stream));
        for(int n:{1,2051,2052,2053,2054,2055,4096,8193,16384,32768,8193,16385}){
            int groups=n/4,width=std::min(n,cap);
            if(groups<index.groups()){
                CUDA(index.truncate(groups));
                // Replace a discarded suffix. Never alter the accepted prefix.
                for(int j=groups*D;j<capacity*D;++j)hk[j]=normal(rng);
                CUDA(cudaMemcpyAsync(keys+groups*D,hk.data()+groups*D,(capacity-groups)*D*4,cudaMemcpyHostToDevice,stream));
            }
            CUDA(index.update(keys,groups));
            int32_t hs[4]={n-1,n,groups,width};
            CUDA(cudaMemcpyAsync(step,hs,sizeof(hs),cudaMemcpyHostToDevice,stream));
            qsa_block_scores(keys,dead,q,step,1,stride,shape,native,stream,groups+1);
            qsa_block_topk(native,step,1,stride,cap,shape,a,stream,groups+1);
            CUDA(index.score(q,dead,n,width,tree,stride,true));
            CUDA(cudaMemcpyAsync(sn.data(),native,(groups+1)*4,cudaMemcpyDeviceToHost,stream));
            CUDA(cudaMemcpyAsync(st.data(),tree,(groups+1)*4,cudaMemcpyDeviceToHost,stream));
            CUDA(cudaStreamSynchronize(stream));
            if(!std::equal(sn.begin(),sn.begin()+groups+1,st.begin())){
                std::fprintf(stderr,"dense score mismatch pattern=%d prefix=%d\n",pattern,n);return 4;
            }
            CUDA(index.score(q,dead,n,width,tree,stride));
            qsa_block_topk(tree,step,1,stride,cap,shape,b,stream,groups+1);
            CUDA(cudaMemcpyAsync(ha.data(),a,width*4,cudaMemcpyDeviceToHost,stream));
            CUDA(cudaMemcpyAsync(hb.data(),b,width*4,cudaMemcpyDeviceToHost,stream));
            CUDA(cudaMemcpyAsync(st.data(),tree,(groups+1)*4,cudaMemcpyDeviceToHost,stream));
            CUDA(cudaStreamSynchronize(stream));
            if(!std::equal(ha.begin(),ha.begin()+width,hb.begin())){
                std::fprintf(stderr,"selected-cell mismatch pattern=%d prefix=%d\n",pattern,n);return 5;
            }
            int pruned=0;for(int i=0;i<groups;++i)if(st[i]<0)++pruned;
            std::printf("pattern=%d prefix=%d pruned=%d/%d parity=PASS\n",pattern,n,pruned,groups);
            ++cases;
        }
      }
      CUDA(cudaStreamSynchronize(stream));
    }
    CUDA(cudaFree(keys));CUDA(cudaFree(q));CUDA(cudaFree(dead));CUDA(cudaFree(native));CUDA(cudaFree(tree));CUDA(cudaFree(step));CUDA(cudaFree(a));CUDA(cudaFree(b));CUDA(cudaStreamDestroy(stream));
    std::printf("PASS %d cases; GPU synthetic only\n",cases);
    return 0;
}
