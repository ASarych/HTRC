// Differential CPU-parity & RTX 5070 Ti latency benchmark for tree_select_512 (32K..1M)
#include "../source/far_attention.cu"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace htrc_attn {
static void ck(cudaError_t e){if(e!=cudaSuccess){std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e));std::exit(1);}}
template<class T> T* to_dev(const std::vector<T>& v){
    T* p=nullptr; ck(cudaMalloc(&p,v.size()*sizeof(T)));
    ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    return p;
}

static std::vector<int> cpu_reference_tree512(
    Geometry geo, const std::vector<float>& g, const std::vector<float>& r,
    const std::vector<float>& q, int n) {
    namespace S = htrc_tree;
    std::vector<int> ids(S::count(n), -1);
    if (n <= S::B) { for (int i=0;i<n;++i) ids[i]=i; return ids; }
    float norm[Q];
    for (int j=0;j<Q;++j) {
        double v=0;
        for (int d=0;d<D;++d) v += double(q[j*D+d])*double(q[j*D+d]);
        norm[j] = float(std::sqrt(v));
    }
    auto upper = [&](int l, int idx) {
        float hi = -1e38f;
        for (int h=0;h<H;++h) {
            int node = (geo.offsets[l] + idx)*H + h;
            for (int gh=0;gh<G;++gh) {
                int j = h*G + gh;
                double dot = 0;
                for (int d=0;d<D;++d) dot += double(q[j*D+d])*double(g[(size_t)node*D+d]);
                float sc = float(dot) + norm[j]*r[node];
                if (sc > hi) hi = sc;
            }
        }
        return hi;
    };
    S::Heap heap{}; heap.size = 0;
    int end = S::remote_leaves(n)*L, start = 0;
    for (int l = geo.levels-1; l >= 0; --l) {
        int span = geo.sizes[l];
        while (start + span <= end) {
            int i = start / span;
            heap.push({l, i, upper(l, i)});
            start += span;
        }
    }
    int picked[S::R]={}, k=0, expanded=0;
    while (k < S::R && heap.size && expanded < S::E) {
        auto node = heap.pop();
        if (!node.level) picked[k++] = node.index;
        else {
            ++expanded;
            int l = node.level - 1, base = node.index * F;
            for (int c=0;c<F;++c) heap.push({l, base+c, upper(l, base+c)});
        }
    }
    S::finish(picked, k, n, ids.data());
    return ids;
}

void bench_ctx(int capacity, int N) {
    Geometry geo{};
    int size=L, total=0;
    for(int n=capacity/L; n; n/=F){
        geo.offsets[geo.levels]=total; geo.sizes[geo.levels++]=size;
        total+=n; size*=F;
    }
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> g_f32((size_t)total*H*D), radius((size_t)total*H, 0.5f), q(Q*D);
    for(auto& x : g_f32) x = dist(rng);
    for(auto& x : q) x = dist(rng);
    for(int hot : {17, 113, 307, 451}) {
        if(hot*L >= N - 512) continue;
        int i = hot;
        for(int l=0; l<geo.levels; ++l){
            g_f32[(size_t)(geo.offsets[l]+i)*H*D] = 3.0f;
            i /= F;
        }
    }
#ifdef HTRC_FP16_SUMMARY
    std::vector<SumT> g_dev(g_f32.size());
    for (size_t i = 0; i < g_f32.size(); ++i) {
        g_dev[i] = __float2half_rn(g_f32[i]);
        g_f32[i] = __half2float(g_dev[i]);
    }
#else
    const auto& g_dev = g_f32;
#endif
    const auto cpu_ids = cpu_reference_tree512(geo, g_f32, radius, q, N);

    auto* dg=to_dev(g_dev); auto* dr=to_dev(radius); auto* dq=to_dev(q);
    auto* ds=to_dev(std::vector<int>(4)); auto* base=to_dev(std::vector<int>{0,N,0,17});
    auto* ids=to_dev(std::vector<int>(512,-1)); auto* status=to_dev(std::vector<int>(1));

    tree_select_512<<<1,D>>>(geo,dg,dr,dq,base,capacity,ids,ds,status);
    ck(cudaDeviceSynchronize());
    int meta[4], output[512], st;
    ck(cudaMemcpy(meta,ds,sizeof(meta),cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(output,ids,sizeof(output),cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&st,status,sizeof(st),cudaMemcpyDeviceToHost));
    assert(st==0 && meta[1]==N && meta[3]==512);
    for(int i=0;i<512;++i) assert(output[i]==cpu_ids[i]);

    cudaEvent_t a,b; ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    std::vector<double> times;
    for(int w=0;w<20;++w) tree_select_512<<<1,D>>>(geo,dg,dr,dq,base,capacity,ids,ds,status);
    ck(cudaDeviceSynchronize());
    for(int r=0;r<9;++r){
        ck(cudaEventRecord(a));
        for(int i=0;i<100;++i) tree_select_512<<<1,D>>>(geo,dg,dr,dq,base,capacity,ids,ds,status);
        ck(cudaEventRecord(b)); ck(cudaEventSynchronize(b));
        float ms=0; ck(cudaEventElapsedTime(&ms,a,b));
        times.push_back(1000.0*ms/100.0);
    }
    std::sort(times.begin(), times.end());
    std::printf("TREE512 %s cap=%7d N=%7d cpu_parity=EXACT(0/512) median_us=%6.3f p90_us=%6.3f\n",
#ifdef HTRC_FP16_SUMMARY
                "FP16",
#else
                "FP32",
#endif
                capacity, N, times[4], times[8]);
    ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    for(void* p:{(void*)dg,(void*)dr,(void*)dq,(void*)ds,(void*)base,(void*)ids,(void*)status}) ck(cudaFree(p));
}
}
int main(){
    htrc_attn::bench_ctx(32768, 32512);
    htrc_attn::bench_ctx(131072, 130816);
    htrc_attn::bench_ctx(262144, 261888);
    htrc_attn::bench_ctx(524288, 524032);
    htrc_attn::bench_ctx(1048576, 1048320);
    return 0;
}
