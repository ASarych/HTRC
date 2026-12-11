// Compile with the same NVCC defines as the module. This intentionally calls
// the actual selector kernel, without model weights or a 256k prefill pass.
#include "../source/far_attention.cu"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace htrc_attn {
static void ck(cudaError_t e){if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}}
template<class T> T* device(const std::vector<T>& v){
    T* p=nullptr;ck(cudaMalloc(&p,v.size()*sizeof(T)));
    ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;
}
int smoke(){
    constexpr int capacity=262144, N=261888, hot=16;
    Geometry geo{};
    int size=L,total=0;
    for(int n=capacity/L;n;n/=F){
        geo.offsets[geo.levels]=total;geo.sizes[geo.levels++]=size;
        total+=n;size*=F;
    }
    std::vector<float> g((size_t)total*H*D), radius((size_t)total*H), q(Q*D);
    q[0]=1;
    int i=hot;
    for(int l=0;l<geo.levels;++l){
        g[(size_t)(geo.offsets[l]+i)*H*D]=10; i/=F;
    }
    auto* dg=device(g);auto* dr=device(radius);auto* dq=device(q);
    auto* ds=device(std::vector<int>(4));auto* base=device(std::vector<int>{0,N,0,17});
    auto* ids=device(std::vector<int>(512,-1));auto* status=device(std::vector<int>(1));
    tree_select_512<<<1,D>>>(geo,dg,dr,dq,base,capacity,ids,ds,status);
    ck(cudaDeviceSynchronize());
    int meta[4],output[512],st;
    ck(cudaMemcpy(meta,ds,sizeof(meta),cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(output,ids,sizeof(output),cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&st,status,sizeof(st),cudaMemcpyDeviceToHost));
    assert(st==0&&meta[1]==N&&meta[3]==512);
    assert(std::binary_search(output,output+512,hot*L));
    for(int i=1;i<512;++i)assert(output[i-1]<output[i]);
    for(int i=0;i<L;++i)assert(output[512-L+i]==N-L+i);
    for(void* p:{(void*)dg,(void*)dr,(void*)dq,(void*)ds,(void*)base,(void*)ids,(void*)status})ck(cudaFree(p));
    std::puts("PASS: real CUDA selector at 256k: distant leaf, causal order, and exact recent suffix");
    return 0;
}
}
int main(){return htrc_attn::smoke();}
