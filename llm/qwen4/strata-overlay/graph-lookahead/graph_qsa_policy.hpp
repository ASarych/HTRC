#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define QSA_G_HD __host__ __device__
#else
#define QSA_G_HD
#endif
namespace qsa_graph_policy {
constexpr int page_cells=4, max_pages=262144, max_width=2051;
// The target has not yet appended the current token. Never stage its
// mutable tail page, including the page closed by this token.
QSA_G_HD inline int sealed_pages(int pos,int capacity){
    if(pos<0||capacity<1||capacity>max_pages||pos/4>capacity)return 0;
    return pos/4;
}
QSA_G_HD inline int prediction_cells(int sealed){return sealed>0?sealed*4:1;}
QSA_G_HD inline int prediction_width(int cells){return cells<max_width?cells:max_width;}
// Native top-k emits ascending cell IDs. Select first missing page once,
// in ascending page order. This is not score-priority within the top set.
QSA_G_HD inline bool eligible(int id,int previous,int sealed,int resident){
    return id>=0 && id/4<sealed && (previous<0||previous/4!=id/4) && resident==-1;
}
inline bool settings(int lead,int budget,int mib){return lead>=1&&lead<=4&&budget>=1&&budget<=513&&mib>=1&&mib<=256;}
} // namespace qsa_graph_policy
#undef QSA_G_HD
