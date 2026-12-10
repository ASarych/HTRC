#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define HTRC_CAP_HD __host__ __device__
#else
#define HTRC_CAP_HD
#endif
namespace htrc_stream_capacity {
struct Partitions { int groups=0,span=0; };
HTRC_CAP_HD inline int leaf_count(int tokens,int leaf){
    return tokens>0&&leaf>0?1+(tokens-1)/leaf:0;
}
// Scratch partitions are a scheduling choice, never a context limit.
// Contiguous leaf ranges cover the entire active prefix exactly once.
HTRC_CAP_HD inline Partitions partition(int tokens,int leaf,int scratch){
    const int n=leaf_count(tokens,leaf);
    if(!n||scratch<1)return {};
    const int span=1+(n-1)/scratch;
    return {1+(n-1)/span,span};
}
template<int L,int F,int H,int Q,int D>
inline size_t fixed_bytes(int cells){
    if(cells<1)return 0;
    size_t nodes=0;
    for(int n=cells/L;n;n/=F)nodes+=size_t(n)*H;
    return (size_t(H)*D+nodes*(2*D+2)+size_t(Q)*(D+1))*sizeof(float)
          +size_t(leaf_count(cells,L))*sizeof(unsigned)+sizeof(int);
}
template<int Q,int D>
inline constexpr size_t bytes_per_partition(){return size_t(Q)*(D+1)*sizeof(float);}
template<int L,int F,int H,int Q,int D>
inline int choose_scratch(int cells,size_t budget,int preferred){
    if(cells<1||preferred<1)return 0;
    const size_t base=fixed_bytes<L,F,H,Q,D>(cells);
    const size_t row=bytes_per_partition<Q,D>();
    if(budget<base||budget-base<row)return 0;
    size_t count=(budget-base)/row;
    if(count>size_t(preferred))count=size_t(preferred);
    const int leaves=leaf_count(cells,L);
    if(count>size_t(leaves))count=size_t(leaves);
    return int(count);
}
} // namespace htrc_stream_capacity
#undef HTRC_CAP_HD
