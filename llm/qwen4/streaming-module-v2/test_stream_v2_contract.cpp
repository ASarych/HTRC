#include "stream_v2_contract.hpp"
#include <cassert>
#include <iostream>
using namespace htrc_stream_v2;
int main(){
    HtrcModuleV2 api{2,sizeof(HtrcModuleV2),64,16,2,256,4,formats,
        [](void**,int,size_t,const float*,cudaStream_t)noexcept->cudaError_t{return cudaError_t(0);},
        [](const void*)noexcept->size_t{return 1;},
        [](void*,const Pages*,const float*,const int32_t*,const int32_t*,float,float,int,int*,int*,Demand*)noexcept->cudaError_t{return cudaError_t(0);},
        [](void*,float*)noexcept->cudaError_t{return cudaError_t(0);},[](void*)noexcept{}};
    assert(module_name("stream-l64-v2-20261209"));
    for(auto s:{"","../foo","foo.dll","FOO","a/b","a\\b","foo\r","123456789012345678901234567890123"})assert(!module_name(s));
    assert(compatible(&api));assert(!compatible(nullptr));
    auto b=api;b.version=1;assert(!compatible(&b));b=api;b.bytes--;assert(!compatible(&b));
    b=api;b.plan=nullptr;assert(!compatible(&b));b=api;b.leaf=12;assert(!compatible(&b));
    b=api;b.format_mask=16;assert(!compatible(&b));
    int table[32]{},ids[1]{},step[4]{},status=0,other=0;unsigned masks[2]{};
    int slots[4]{},mapped[4]{};Pages p{};p.logical_pages=32;p.physical_slots=2;p.table=table;
    for(int f=0;f<4;++f){p.format=f;for(int a=0;a<4;++a){p.slots[a]=a<planes(f)?slots+a:nullptr;p.mapped[a]=a<planes(f)?mapped+a:nullptr;}
        assert(supports(&api,p,128));b=api;b.format_mask=1u<<((f+1)%4);assert(!supports(&b,p,128));}
    Demand d{masks,ids,step,&status,2,64,128,.25f};
    assert(matches_demand(&api,d,128,ids,step,&status,.25f));
    assert(!matches_demand(&api,d,128,ids,step,&other,.25f));
    assert(!matches_demand(&api,d,128,ids,step,&status,0.f));
    d.mask_capacity=1;assert(!matches_demand(&api,d,128,ids,step,&status,.25f));
    d.mask_capacity=2;d.leaf_cells=32;assert(!matches_demand(&api,d,128,ids,step,&status,.25f));
    std::cout<<"PASS: V2 ABI, immutable name, format mask and borrowed demand checks\n";
}
