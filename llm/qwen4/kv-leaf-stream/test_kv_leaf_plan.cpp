#include "kv_leaf_plan.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
#include <vector>
using namespace htrc_kv;
int main(){
    assert(bytes_per_page(Format::f16)==8192);
    assert(bytes_per_page(Format::i8)==4224);
    assert(bytes_per_page(Format::q4)==2304);
    assert(bytes_per_page(Format::k8v4)==3264);
    for(int d=0;d<256;++d){
        assert(q4_byte(d)>=0&&q4_byte(d)<144);
        assert(q4_byte(d)==(d/32)*18+2+(d%16));
        assert(q4_scale_byte(d)==(d/32)*18);
        assert(q8_scale_index(d)==d/64);
        for(int b=0;b<256;++b)assert(q4_code(uint8_t(b),d)==((d%32<16?b%16:b/16)-8));
    }
    std::mt19937 rng(19); int cases=0;
    for(int n: {1,3,4,5,63,64,65,127,128,129,511,512,513,4096,32768,1048576}){
        const int np=page_count(n),nl=leaf_count(n);
        for(int cap: {0,1,4,15,16,17,128,1024,4096,262144}){
            const int ns=std::max(1,std::min(np,cap));
            std::vector<unsigned> masks(nl);
            std::vector<int32_t> table(np,-1), ids(cap+2,-777);
            std::vector<uint8_t> hot(nl,99);
            for(int i=0,slot=0;i<np;++i)if((rng()&3)==0&&slot<ns)table[i]=slot++;
            for(int i=0;i<nl;++i)masks[i]=(rng()&3)?0x80000001u:0;
            for(int all=0;all<2;++all){
                if(all)std::fill(masks.begin(),masks.end(),1u);
                auto p=plan(n,ns,cap,masks.data(),table.data(),ids.data(),hot.data());
                assert(p.valid); std::vector<int> want;int h=0,c=0;
                for(int i=0;i<np;++i)if(masks[(i*4)/64])want.push_back(i*4);
                for(int l=0;l<nl;++l){bool ready=true;
                    for(int j=l*16;j<std::min(np,l*16+16);++j)ready&=table[j]>=0;
                    assert(hot[l]==(masks[l]&&ready));
                    if(masks[l]){if(ready)++h;else ++c;}
                }
                assert(p.pages==int(want.size())&&p.hot_leaves==h&&p.cold_leaves==c);
                assert(p.width==(p.pages<=std::min(ns,cap)?p.pages:0));
                for(int i=0;i<std::min(p.pages,std::min(ns,cap));++i)assert(ids[i]==want[i]&&ids[i]<n);
                assert(ids[cap]==-777&&ids[cap+1]==-777);++cases;
            }
        }
    }
    unsigned mask=1; int32_t table=-2, id=0;uint8_t hot=0;
    assert(!plan(1,1,1,&mask,&table,&id,&hot).valid);
    table=1; assert(!plan(1,1,1,&mask,&table,&id,&hot).valid);
    table=-1; assert(!plan(0,1,1,&mask,&table,&id,&hot).valid);
    auto p=plan(1,1,0,&mask,&table,nullptr,&hot);assert(p.valid&&p.pages==1&&p.width==0&&!hot);
    std::cout<<cases<<" page-plan cases PASS; byte geometry and q4 code tests PASS\n";
}
