#pragma once
// Host-side page-copy description, independent of the attention operator.
#include <cstddef>
#include <cstdint>
#include <limits>

namespace htrc_page_dma {
constexpr int batch_limit=128, max_pages=262144;
struct Plane {
    const uint8_t* cpu=nullptr;
    const uint8_t* mapped=nullptr;
    uint8_t* stage=nullptr;
    size_t stride=0;
};
struct Copy { void* dst; const void* cpu; const void* mapped; size_t bytes; };
struct Stats { uint64_t pages=0,runs=0,copies=0,bytes=0,submissions=0,batches=0; };
inline int batch_mode(const char* value) {
    return value&&value[0]=='1'&&value[1]=='\0'?1:
           value&&value[0]=='2'&&value[1]=='\0'?2:0;
}
inline bool span(const void* p,size_t stride,int count,uintptr_t& first,uintptr_t& last){
    if(!p||!stride||count<1||stride>std::numeric_limits<size_t>::max()/size_t(count))return false;
    first=reinterpret_cast<uintptr_t>(p);
    const size_t n=stride*size_t(count);
    if(n-1>std::numeric_limits<uintptr_t>::max()-first)return false;
    last=first+n-1;return true;
}
// Validate the entire list before submitting ANY copies. The caller proves
// that these spans belong to its live pinned-host/device allocations and
// that the CPU and mapped views are aliases. No allocation or alias cache.
inline bool validate(const Plane* planes,int n,const int32_t* ids,int count,int capacity,int slots){
    if(!planes||n<1||n>4||capacity<1||capacity>max_pages||slots<1||slots>capacity||
       count<0||count>slots||(count&&!ids))return false;
    for(int i=0;i<count;++i)if(ids[i]<0||ids[i]>=capacity||(i&&ids[i]<=ids[i-1]))return false;
    uintptr_t lo[4]{},hi[4]{};size_t per_page=0;
    for(int a=0;a<n;++a){
        auto p=planes[a];uintptr_t x=0,y=0;
        if(!span(p.cpu,p.stride,capacity,x,y)||!span(p.mapped,p.stride,capacity,x,y)||
           !span(p.stage,p.stride,slots,lo[a],hi[a])||
           p.stride>std::numeric_limits<size_t>::max()-per_page)return false;
        per_page+=p.stride;
        for(int b=0;b<a;++b)if(lo[a]<=hi[b]&&lo[b]<=hi[a])return false;
    }
    return !count||per_page<=std::numeric_limits<size_t>::max()/size_t(count);
}
// Runs are adjacent logical pages packed in ascending order in the stage.
// Only independent, disjoint destination copies are grouped into one batch.
// Stop at first submission error: never retry a potentially submitted batch.
template<class Emit>
inline bool visit(const Plane* planes,int n,const int32_t* ids,int count,int capacity,int slots,
                  Emit emit,Stats& stats){
    stats={};
    if(!validate(planes,n,ids,count,capacity,slots))return false;
    Stats s{};s.pages=uint64_t(count);
    Copy copies[batch_limit];int used=0;
    for(int i=0;i<count;){
        int end=i+1;while(end<count&&ids[end]==ids[end-1]+1)++end;
        ++s.runs;
        for(int a=0;a<n;++a){
            auto p=planes[a];size_t src=size_t(ids[i])*p.stride,dst=size_t(i)*p.stride;
            size_t len=size_t(end-i)*p.stride;
            copies[used++]={p.stage+dst,p.cpu+src,p.mapped+src,len};
            ++s.copies;s.bytes+=len;
            if(used==batch_limit){if(!emit(copies,used,s))return false;used=0;}
        }
        i=end;
    }
    if(used&&!emit(copies,used,s))return false;
    stats=s;return true;
}
} // namespace htrc_page_dma
