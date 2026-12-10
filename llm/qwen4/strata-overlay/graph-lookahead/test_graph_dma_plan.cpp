#include "graph_dma_plan.hpp"
#include <cassert>
#include <iostream>
#include <random>
#include <set>
using namespace htrc_dma;
int main(){
    int32_t record[]={40,4,0,1,4,9};
    auto p=make_plan(record,6,41,64,4);
    assert(p.valid&&p.pages.size()==4&&p.runs.size()==3);
    assert(p.runs[0].page==0&&p.runs[0].slot==0&&p.runs[0].count==2);
    assert(!make_plan(record,6,42,64,4).valid);
    record[5]=10;assert(!make_plan(record,6,41,64,4).valid);
    record[5]=4;assert(!make_plan(record,6,41,64,4).valid);
    record[5]=3;assert(!make_plan(record,6,41,64,4).valid);
    record[5]=-1;assert(!make_plan(record,6,41,64,4).valid);
    record[1]=5;assert(!make_plan(record,6,41,64,4).valid);
    record[1]=0;assert(make_plan(record,6,41,64,4).valid);
    uintptr_t out=0;
    assert(alias_span(10000,20000,4096,21024,64,32,out)&&out==11024);
    assert(!alias_span(10000,20000,4096,21024,128,32,out));
    assert(!alias_span(10000,20000,4096,19999,64,32,out));
    assert(!alias_span(10000,20000,4096,21024,SIZE_MAX,2,out));
    assert(!alias_span(UINTPTR_MAX-3,20000,4096,20000,64,32,out));
    std::mt19937 rng(71);
    for(int t=0;t<5000;++t){
        int cap=2+rng()%2048,budget=1+rng()%std::min(cap,max_budget),pos=1+rng()%(cap*4-1);
        int sealed=(pos-1)/4;
        std::set<int32_t> want;
        if(sealed)for(int j=0;j<budget;++j)want.insert(rng()%sealed);
        std::vector<int32_t> r(size_t(budget+2),-1);
        r[0]=pos-1;r[1]=int(want.size());std::copy(want.begin(),want.end(),r.begin()+2);
        auto q=make_plan(r.data(),r.size(),pos,cap,budget);
        assert(q.valid&&q.pages==std::vector<int32_t>(want.begin(),want.end()));
        int slot=0;
        for(auto a:q.runs){assert(a.slot==slot&&a.count>0);for(int j=0;j<a.count;++j)assert(q.pages[slot++]==a.page+j);}
        assert(slot==int(want.size()));
        if(pos+1<cap*4)assert(!make_plan(r.data(),r.size(),pos+1,cap,budget).valid);
        if(!want.empty()){r[2]=sealed;assert(!make_plan(r.data(),r.size(),pos,cap,budget).valid);}
        size_t stride=16*(1+rng()%256), offset=16*(rng()%256), bytes=offset+stride*cap;
        assert(alias_span(100000,200000,bytes,200000+offset,stride,cap,out)&&out==100000+offset);
        assert(!alias_span(100000,200000,bytes-1,200000+offset,stride,cap,out));
    }
    std::cout<<"PASS: 5000 random DMA plans and alias bounds, stale/malformed records\n";
}
