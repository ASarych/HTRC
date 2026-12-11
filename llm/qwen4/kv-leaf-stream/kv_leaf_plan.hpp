#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define HTRC_HD __host__ __device__
#else
#define HTRC_HD
#endif
namespace htrc_kv {
constexpr int leaf_cells=64, page_cells=4, head_dim=256, kv_heads=2;
constexpr int max_cells=1048576;
enum class Format : int { f16=0, i8=1, q4=2, k8v4=3 };
HTRC_HD inline int page_count(int n) { return (n+page_cells-1)/page_cells; }
HTRC_HD inline int leaf_count(int n) { return (n+leaf_cells-1)/leaf_cells; }
HTRC_HD inline int leaf_pages(int n,int leaf) {
    int left=n-leaf*leaf_cells;
    if(left<=0)return 0;
    return page_count(left<leaf_cells?left:leaf_cells);
}
HTRC_HD inline int page_id(int leaf,int page){return leaf*(leaf_cells/page_cells)+page;}
HTRC_HD inline int representative(int leaf,int page){return page_id(leaf,page)*page_cells;}
HTRC_HD inline int q4_code(uint8_t b,int d){return int((d&16)?b>>4:b&15)-8;}
HTRC_HD inline int q4_byte(int d){return (d/32)*18+2+(d%16);}
HTRC_HD inline int q4_scale_byte(int d){return (d/32)*18;}
HTRC_HD inline int q8_scale_index(int d){return d/64;}
HTRC_HD inline bool q4_side(Format f,bool v){return f==Format::q4||(f==Format::k8v4&&v);}
HTRC_HD inline bool i8_side(Format f,bool v){return f==Format::i8||(f==Format::k8v4&&!v);}
HTRC_HD inline bool known_format(Format f){return f==Format::f16||f==Format::i8||f==Format::q4||f==Format::k8v4;}
HTRC_HD inline int row_bytes(Format f,bool v){return q4_side(f,v)?144:i8_side(f,v)?264:512;}
HTRC_HD inline int bytes_per_page(Format f){return page_cells*kv_heads*(row_bytes(f,false)+row_bytes(f,true));}
// No eviction may occur when the union exceeds slots. In that case the
// caller uses the authoritative mapped-host planes for nonresident pages.
struct Plan {int pages=0, width=0, hot_leaves=0, cold_leaves=0; bool valid=false;};
// Sequential correctness reference, also usable in a one-thread device probe.
// masks: one union-of-heads bitmask per leaf. ids are one token per page,
// strictly increasing, not a replacement attention selection.
HTRC_HD inline Plan plan(int n,int nslots,int ids_capacity,const unsigned* masks,
                         const int32_t* table,int32_t* ids,uint8_t* hot){
    Plan p{};
    if(n<=0||n>max_cells||nslots<=0||nslots>page_count(max_cells)||
       ids_capacity<0||!masks||!table||!hot||(ids_capacity&&!ids))return p;
    const int limit=nslots<ids_capacity?nslots:ids_capacity;
    for(int l=0;l<leaf_count(n);++l){
        hot[l]=0;
        if(!masks[l])continue;
        bool ready=true;
        for(int j=0;j<leaf_pages(n,l);++j){
            const int page=page_id(l,j),slot=table[page];
            if(slot < -1 || slot>=nslots)return Plan{};
            ready=ready&&slot>=0;
            if(p.pages<limit)ids[p.pages]=representative(l,j);
            ++p.pages;
        }
        hot[l]=ready?1:0;
        if(ready)++p.hot_leaves;else ++p.cold_leaves;
    }
    p.width=p.pages<=limit?p.pages:0;
    p.valid=true;
    return p;
}
} // namespace htrc_kv
#undef HTRC_HD
