#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define HTRC_V2_HD __host__ __device__
#else
#define HTRC_V2_HD
#endif
namespace htrc_stream_v2 {
constexpr int page_cells=4, max_cells=1048576, max_pages=max_cells/page_cells;
constexpr uint32_t formats=15u;
enum Format : int32_t { f16=0,i8=1,q4=2,k8v4=3 };
enum Tier : int32_t { invalid=-1,resident=0,staged=1,host=2 };
// Plane order matches native copy runs: K,V (f16/q4); K,V,Kscale,Vscale
// (i8); K,Kscale,V (k8v4). Every plane is in page-major native layout.
struct Pages {
    const void* slots[4]{};
    const void* mapped[4]{};
    const void* stage[4]{};
    const int32_t* table=nullptr;
    const int32_t* stage_record=nullptr; // [position,count,ascending page IDs]
    int32_t format=f16,logical_pages=0,physical_slots=0,stage_slots=0;
};
struct Location { Tier tier=invalid;int32_t index=-1; };
// A device-side borrowed demand view, valid through the corresponding
// evaluate call. Masks are authoritative, not a speculative selection.
struct Demand {
    const unsigned* masks=nullptr;
    const int32_t* selected=nullptr;
    const int32_t* step=nullptr; // native [pos,nkv,nbid,width]
    const int* status=nullptr;
    int32_t mask_capacity=0,leaf_cells=0,cell_capacity=0;
    float lambda=0;
};
HTRC_V2_HD inline int planes(int fmt){return fmt==i8?4:fmt==k8v4?3:fmt==f16||fmt==q4?2:0;}
HTRC_V2_HD inline size_t stride(int fmt,int a){
    if(a<0||a>=planes(fmt))return 0;
    return fmt==f16?4096:fmt==q4?1152:fmt==i8?(a<2?2048:64):(a==0?2048:a==1?64:1152);
}
inline bool valid_view(const Pages& p,int capacity){
    int n=planes(p.format);
    if(!n||capacity<1||capacity>max_cells||!p.table||p.logical_pages<(capacity+3)/4||
       p.logical_pages>max_pages||p.physical_slots<1||p.physical_slots>p.logical_pages||
       p.stage_slots<0||p.stage_slots>p.logical_pages||bool(p.stage_slots)!=bool(p.stage_record))return false;
    bool backed=p.mapped[0]!=nullptr;
    if(!backed&&(p.physical_slots<p.logical_pages||p.stage_slots))return false;
    for(int a=0;a<n;++a)if(!p.slots[a]||bool(p.mapped[a])!=backed||bool(p.stage[a])!=bool(p.stage_slots))return false;
    for(int a=n;a<4;++a)if(p.slots[a]||p.mapped[a]||p.stage[a])return false;
    return true;
}
// All arrays and metadata must be held by the session through evaluation.
// The stage record is validated by the host DMA planner before publication.
HTRC_V2_HD inline Location locate(const Pages& p,int page,int pos){
    if(page<0||page>=p.logical_pages||pos<0||page>pos/page_cells||!p.table)return {};
    int sl=p.table[page];
    if(sl>=0)return sl<p.physical_slots?Location{resident,sl}:Location{};
    if(sl!=-1)return {};
    if(p.stage_record&&p.stage_slots>0&&page<pos/page_cells&&p.stage_record[0]==pos){
        int n=p.stage_record[1];
        if(n>=0&&n<=p.stage_slots){
            int lo=0,hi=n;
            while(lo<hi){int m=lo+(hi-lo)/2;if(p.stage_record[m+2]<page)lo=m+1;else hi=m;}
            if(lo<n&&p.stage_record[lo+2]==page)return {staged,lo};
        }
    }
    return p.mapped[0]?Location{host,page}:Location{};
}
HTRC_V2_HD inline bool demand_shape(const Demand& d,int tokens,int ns){
    return d.masks&&d.selected&&d.step&&d.status&&d.cell_capacity>0&&d.cell_capacity<=max_cells&&
           tokens>0&&tokens<=d.cell_capacity&&ns>0&&ns<=tokens&&ns<=2051&&
           d.leaf_cells>=page_cells&&d.leaf_cells<=512&&d.leaf_cells%page_cells==0&&
           d.mask_capacity>=(d.cell_capacity+d.leaf_cells-1)/d.leaf_cells&&
           d.lambda>=0.f&&d.lambda<=1.f;
}
HTRC_V2_HD inline bool required(const Demand& d,int page,int tokens,int ns){
    if(page<0||page>=(tokens+3)/4||!d.masks[page*page_cells/d.leaf_cells])return false;
    if(d.lambda>0.f)return true;
    int t=page*page_cells,lo=0,hi=ns;
    while(lo<hi){int m=lo+(hi-lo)/2;if(d.selected[m]<t)lo=m+1;else hi=m;}
    return lo<ns&&d.selected[lo]<t+page_cells;
}
// Conservative one-token-ahead hint: skip current mutable tail and pages
// already resident. No demand page is removed from actual evaluation.
HTRC_V2_HD inline bool candidate(const Demand& d,const Pages& p,int page,int pos,int ns){
    return page>=0&&page<pos/page_cells&&page<p.logical_pages&&p.table[page]==-1&&required(d,page,pos+1,ns);
}
} // namespace htrc_stream_v2
#undef HTRC_V2_HD
