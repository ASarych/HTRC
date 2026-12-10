#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace htrc_dma {
constexpr int max_pages=262144, max_budget=513, cells_per_page=4;
struct Run { int page, slot, count; };
struct Plan { bool valid=false; std::vector<int32_t> pages; std::vector<Run> runs; };
// Record: [source position, count, sorted unique page IDs, padding].
// It is a hint only. A stale/malformed record is rejected as a whole.
inline Plan make_plan(const int32_t* record, size_t words, int next_pos,
                      int capacity, int budget) {
    if(!record||capacity<1||capacity>max_pages||budget<1||budget>max_budget||
       budget>capacity||words!=size_t(budget+2)||next_pos<1||next_pos>=capacity*cells_per_page||
       record[0]!=next_pos-1||record[1]<0||record[1]>budget) return {};
    Plan p; const int sealed=record[0]/cells_per_page;
    for(int i=0;i<record[1];++i){
        int id=record[i+2];
        if(id<0||id>=sealed||(i&&id<=record[i+1]))return {};
        p.pages.push_back(id);
        if(!p.runs.empty()&&p.runs.back().page+p.runs.back().count==id)++p.runs.back().count;
        else p.runs.push_back({id,i,1});
    }
    p.valid=true;return p;
}
// Translate a device-mapped subplane to its true pinned CPU alias only
// within the original allocation. No pointer arithmetic on unrelated objects.
inline bool alias_span(uintptr_t cpu,uintptr_t gpu,size_t bytes,uintptr_t plane,
                       size_t stride,int capacity,uintptr_t& out){
    if(!cpu||!gpu||!bytes||!stride||capacity<1||capacity>max_pages||plane<gpu||
       stride>std::numeric_limits<size_t>::max()/size_t(capacity))return false;
    const size_t need=stride*size_t(capacity); const uintptr_t off=plane-gpu;
    if(off>bytes||need>bytes-size_t(off)||off>std::numeric_limits<uintptr_t>::max()-cpu||
       need-1>std::numeric_limits<uintptr_t>::max()-(cpu+off))return false;
    out=cpu+off;return true;
}
} // namespace htrc_dma
