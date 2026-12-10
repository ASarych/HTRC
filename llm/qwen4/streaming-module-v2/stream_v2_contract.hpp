#pragma once
#include "htrc_hot_v2.h"
#include <cmath>
#include <string_view>

namespace htrc_stream_v2 {
inline bool module_name(std::string_view s){
    if(s.empty()||s.size()>32)return false;
    for(char c:s)if(!((c>='a'&&c<='z')||(c>='0'&&c<='9')||c=='-'))return false;
    return true;
}
inline bool compatible(const HtrcModuleV2* a){
    return a&&a->version==2&&a->bytes==sizeof(HtrcModuleV2)&&a->queries==16&&
        a->kv_heads==2&&a->head_dim==256&&a->page_size==4&&
        a->leaf>=4&&a->leaf<=512&&!(a->leaf&(a->leaf-1))&&
        a->format_mask&&(a->format_mask&~formats)==0&&a->create&&a->state_bytes&&
        a->plan&&a->evaluate&&a->destroy;
}
inline bool supports(const HtrcModuleV2* a,const Pages& p,int cells){
    return compatible(a)&&valid_view(p,cells)&&(a->format_mask&(1u<<p.format));
}
inline bool matches_demand(const HtrcModuleV2* a,const Demand& d,int cells,const int32_t* ids,
                           const int32_t* step,const int* status,float lambda){
    return compatible(a)&&d.masks&&d.leaf_cells==int(a->leaf)&&d.cell_capacity==cells&&
        cells>=1&&cells<=max_cells&&d.mask_capacity>=(cells+d.leaf_cells-1)/d.leaf_cells&&
        ids&&step&&status&&d.selected==ids&&d.step==step&&d.status==status&&
        std::isfinite(lambda)&&lambda>=0.f&&lambda<=1.f&&d.lambda==lambda;
}
} // namespace htrc_stream_v2
