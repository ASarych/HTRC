// Focused CUDA regression for far-attention block-uniform tree traversal.
// Build separately from QSA indexer. A host-side timeout is mandatory.
#include "far_attention.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace htrc_attn;
#define CHECK(x) do {cudaError_t e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));return 2;}}while(0)

int main(){
    constexpr int N=256,P=4;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    __half *k,*v,*pk,*pv;float *a,*q,*out;int32_t *table,*ids;
    const size_t bytes=N*H*D*sizeof(__half);
    CHECK(cudaMalloc(&k,bytes));CHECK(cudaMalloc(&v,bytes));
    CHECK(cudaMalloc(&pk,bytes));CHECK(cudaMalloc(&pv,bytes));
    CHECK(cudaMalloc(&a,H*D*sizeof(float)));CHECK(cudaMalloc(&q,Q*D*sizeof(float)));
    CHECK(cudaMalloc(&out,Q*D*sizeof(float)));CHECK(cudaMalloc(&table,N/P*sizeof(int32_t)));
    CHECK(cudaMalloc(&ids,N*sizeof(int32_t)));
    std::vector<__half> hk(N*H*D),hv(hk.size()),hpk(hk.size()),hpv(hk.size());
    std::vector<float> ha(H*D,0.f),hq(Q*D,0.f),result(Q*D);
    std::vector<int32_t> ht(N/P);
    for(int i=0;i<N/P;++i)ht[i]=N/P-1-i; // deliberately permuted physical pages
    for(int t=0;t<N;++t)for(int h=0;h<H;++h)for(int d=0;d<D;++d){
        size_t i=((size_t)t*H+h)*D+d;
        size_t p=(((size_t)ht[t/P]*H+h)*P+t%P)*D+d;
        hk[i]=__float2half((float)((t+3*h+d)%17-8)/16.f);
        hv[i]=__float2half((float)((t+7*h+3*d)%31-15)/16.f);
        hpk[p]=hk[i];hpv[p]=hv[i];
    }
    CHECK(cudaMemcpyAsync(k,hk.data(),bytes,cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(v,hv.data(),bytes,cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(pk,hpk.data(),bytes,cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(pv,hpv.data(),bytes,cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(a,ha.data(),ha.size()*4,cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(table,ht.data(),ht.size()*4,cudaMemcpyHostToDevice,stream));
    int cases=0;
    {
      Forest f;
      CHECK(f.init(N,1,16ull*1024*1024,a,stream));
      Pages pages{pk,pv,table,P,N/P,N/P};
      for(int n:{64,256}){
        CHECK(f.append(k+(size_t)f.closed_leaves()*L*H*D,
                       v+(size_t)f.closed_leaves()*L*H*D,
                       f.closed_leaves(),n/L-f.closed_leaves()));
        // Mode 0: lambda=0, skip unselected siblings.
        // Mode 1: open selected root/leaf, accept disjoint siblings at anchor.
        // Mode 2: force exact across every leaf.
        // Mode 3: all tokens selected, every node opened, nonzero query.
        for(int mode=0;mode<4;++mode){
          std::vector<int32_t> selected;
          if(mode==3){for(int t=0;t<n;++t)selected.push_back(t);}
          else selected={0,7,31};
          float lam=mode==0?0.f:0.1f;
          bool force=mode==2;
          std::fill(hq.begin(),hq.end(),0.f);
          if(mode>=2)for(int j=0;j<Q;++j)for(int d=0;d<D;++d)
              hq[j*D+d]=(float)((j+d)%9-4)/8.f;
          CHECK(cudaMemcpyAsync(q,hq.data(),hq.size()*4,cudaMemcpyHostToDevice,stream));
          CHECK(cudaMemcpyAsync(ids,selected.data(),selected.size()*4,cudaMemcpyHostToDevice,stream));
          std::printf("START prefix=%d mode=%d\n",n,mode);std::fflush(stdout);
          CHECK(f.plan(q,ids,(int)selected.size(),n,lam,1.f,force));
          std::vector<unsigned> masks(n/L);
          CHECK(cudaMemcpyAsync(masks.data(),f.exact_masks(),masks.size()*sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
          CHECK(cudaStreamSynchronize(stream));
          for(int l=0;l<n/L;++l){
              unsigned expected=(l==0||mode>=2)?0xffffu:0u;
              if(masks[l]!=expected){std::fprintf(stderr,"mask mismatch prefix=%d mode=%d leaf=%d got=%x want=%x\n",n,mode,l,masks[l],expected);return 3;}
          }
          for(int l=0;l<n/L;++l)CHECK(f.exact(pages,l,1));
          CHECK(f.finish(out));
          CHECK(cudaMemcpy(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost));
          double maxerr=0;
          for(int j=0;j<Q;++j){
            int h=j/G;std::vector<double> logits(n,-INFINITY);
            double maxlog=-INFINITY;
            for(int t=0;t<n;++t){
                bool sel=std::binary_search(selected.begin(),selected.end(),t);
                if(!sel&&lam==0)continue;
                double dot=0;for(int d=0;d<D;++d)dot+=(double)hq[j*D+d]*__half2float(hk[((size_t)t*H+h)*D+d])/16.;
                logits[t]=dot+(sel?0.:std::log((double)lam));maxlog=std::max(maxlog,logits[t]);
            }
            double denom=0;for(double x:logits)denom+=std::exp(x-maxlog);
            for(int d=0;d<D;++d){
                double y=0;for(int t=0;t<n;++t)y+=std::exp(logits[t]-maxlog)/denom*__half2float(hv[((size_t)t*H+h)*D+d]);
                double error=std::abs(y-result[j*D+d]);
                if(!std::isfinite(error)||error>2e-4){std::fprintf(stderr,"output mismatch prefix=%d mode=%d head=%d feature=%d err=%g\n",n,mode,j,d,error);return 4;}
                maxerr=std::max(maxerr,error);
            }
          }
          ++cases;std::printf("PASS prefix=%d mode=%d max_abs=%g\n",n,mode,maxerr);std::fflush(stdout);
        }
      }
    }
    {
        Forest f;
        int *step,*status;
        CHECK(cudaMalloc(&step,4*sizeof(int)));CHECK(cudaMalloc(&status,sizeof(int)));
        CHECK(f.init(N,4,16ull*1024*1024,a,stream));
        CHECK(f.append(k,v,0,3));
        Pages pages{pk,pv,table,P,N/P,N/P};
        const int selected[]={0,7,31};
        CHECK(cudaMemcpyAsync(ids,selected,sizeof(selected),cudaMemcpyHostToDevice,stream));
        cudaGraph_t graph;cudaGraphExec_t exec;
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        CHECK(f.enqueue_graph(pages,q,ids,step,0.1f,1.f,false,out,status));
        CHECK(cudaStreamEndCapture(stream,&graph));
        CHECK(cudaGraphInstantiate(&exec,graph,0));
        for(int n:{192,197,255}){
            std::vector<float> expected(Q*D);
            CHECK(f.plan(q,ids,3,n,0.1f,1.f,false));
            CHECK(f.exact(pages,0,f.planned_leaves()));CHECK(f.finish(out));
            CHECK(cudaMemcpy(expected.data(),out,expected.size()*4,cudaMemcpyDeviceToHost));
            int hs[]={n-1,n,n/4,3},bad=-1;
            CHECK(cudaMemcpyAsync(step,hs,sizeof(hs),cudaMemcpyHostToDevice,stream));
            CHECK(cudaGraphLaunch(exec,stream));CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaMemcpy(&bad,status,sizeof(int),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost));
            if(bad||result!=expected){std::fprintf(stderr,"graph replay mismatch n=%d status=%d\n",n,bad);return 6;}
        }
        const auto previous=result;
        int invalid[]={255,256,64,3},bad=0;
        CHECK(cudaMemcpyAsync(step,invalid,sizeof(invalid),cudaMemcpyHostToDevice,stream));
        CHECK(cudaGraphLaunch(exec,stream));CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(&bad,status,sizeof(int),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost));
        if(!bad||result!=previous){std::fprintf(stderr,"unsupported graph prefix published output\n");return 7;}
        CHECK(cudaGraphExecDestroy(exec));CHECK(cudaGraphDestroy(graph));
        CHECK(cudaFree(step));CHECK(cudaFree(status));
        std::puts("PASS graph replay, three causal prefixes and unpublished invalid prefix");
    }
    {
        Forest f,ref;
        int *step,*status,*position;
        CHECK(cudaMalloc(&step,4*sizeof(int)));CHECK(cudaMalloc(&status,sizeof(int)));
        CHECK(cudaMalloc(&position,sizeof(int)));
        CHECK(cudaMemsetAsync(position,0,sizeof(int),stream));
        std::fill(hq.begin(),hq.end(),0.f);
        CHECK(cudaMemcpyAsync(q,hq.data(),hq.size()*4,cudaMemcpyHostToDevice,stream));
        CHECK(f.init(N,4,16ull*1024*1024,a,stream));CHECK(ref.init(N,4,16ull*1024*1024,a,stream));
        Pages pages{pk,pv,table,P,N/P,N/P};
        cudaGraph_t graph;cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        CHECK(f.enqueue_graph(pages,q,ids,step,0.1f,1.f,false,out,status,position));
        CHECK(cudaStreamEndCapture(stream,&graph));CHECK(cudaGraphInstantiate(&exec,graph,0));
        for(int n:{254,255,256}){
            const int closed=ref.closed_leaves();
            CHECK(ref.append(k+(size_t)closed*L*H*D,v+(size_t)closed*L*H*D,closed,n/L-closed));
            CHECK(ref.plan(q,ids,3,n,0.1f,1.f,false));
            CHECK(ref.exact(pages,0,ref.planned_leaves()));CHECK(ref.finish(out));
            std::vector<float> expected(Q*D);
            CHECK(cudaMemcpy(expected.data(),out,expected.size()*4,cudaMemcpyDeviceToHost));
            int hs[]={n-1,n,n/4,3},bad=-1,at=-1;
            CHECK(cudaMemcpyAsync(step,hs,sizeof(hs),cudaMemcpyHostToDevice,stream));
            CHECK(cudaGraphLaunch(exec,stream));CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaMemcpy(&bad,status,sizeof(int),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(&at,position,sizeof(int),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost));
            if(bad||at!=n||result!=expected){std::fprintf(stderr,"live graph mismatch n=%d status=%d pos=%d\n",n,bad,at);return 8;}
        }
        const auto previous=result;
        int rewind[]={199,200,50,3},bad=0,at=0;
        CHECK(cudaMemcpyAsync(step,rewind,sizeof(rewind),cudaMemcpyHostToDevice,stream));
        CHECK(cudaGraphLaunch(exec,stream));CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(&bad,status,sizeof(int),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(&at,position,sizeof(int),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost));
        if(!bad||at!=256||result!=previous){std::fprintf(stderr,"live graph accepted a rewind\n");return 9;}
        CHECK(cudaGraphExecDestroy(exec));CHECK(cudaGraphDestroy(graph));
        CHECK(cudaFree(step));CHECK(cudaFree(status));CHECK(cudaFree(position));
        std::puts("PASS live graph closes a leaf and merges parents without host synchronization");
    }
    CHECK(cudaFree(k));CHECK(cudaFree(v));CHECK(cudaFree(pk));CHECK(cudaFree(pv));
    CHECK(cudaFree(a));CHECK(cudaFree(q));CHECK(cudaFree(out));CHECK(cudaFree(table));CHECK(cudaFree(ids));CHECK(cudaStreamDestroy(stream));
    std::printf("PASS %d far-attention cases\n",cases);
    return cases==8?0:5;
}
