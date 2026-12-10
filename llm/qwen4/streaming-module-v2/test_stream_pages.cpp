#include "stream_pages_v2.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
#include <set>
#include <vector>
using namespace htrc_stream_v2;
int main(){
    int32_t table[32],record[]={79,3,0,3,18},step[]={79,80,20,3};
    unsigned masks[]={1,0x8000};int status=0,ids[]={1,15,79};
    std::fill_n(table,32,-1);table[0]=2;
    int slots[4]{},mapped[4]{},stage[4]{};
    Pages p{};p.table=table;p.logical_pages=32;p.physical_slots=8;p.stage_slots=3;p.stage_record=record;
    for(int a=0;a<2;++a){p.slots[a]=slots+a;p.mapped[a]=mapped+a;p.stage[a]=stage+a;}
    assert(valid_view(p,80));assert(locate(p,0,79).tier==resident);
    assert(locate(p,3,79).tier==staged&&locate(p,3,79).index==1);
    assert(locate(p,3,80).tier==host);assert(locate(p,19,79).tier==host);
    assert(locate(p,20,79).tier==invalid);table[4]=-2;assert(locate(p,4,79).tier==invalid);table[4]=-1;
    record[1]=4;assert(locate(p,3,79).tier==host);record[1]=3;
    Demand d{masks,ids,step,&status,2,64,80,0.f};
    assert(demand_shape(d,80,3));assert(required(d,0,80,3)&&required(d,3,80,3)&&required(d,19,80,3));
    assert(!candidate(d,p,0,79,3)&&candidate(d,p,3,79,3)&&!candidate(d,p,19,79,3));
    d.lambda=.1f;assert(candidate(d,p,4,79,3));
    for(int fmt=0;fmt<4;++fmt){p.format=fmt;size_t bytes=0;for(int a=0;a<planes(fmt);++a)bytes+=stride(fmt,a);
        assert(bytes==(fmt==f16?8192:fmt==i8?4224:fmt==q4?2304:3264));}
    std::mt19937 rng(77);
    for(int t=0;t<128;++t){
        int leaf=4*(1<<(rng()%8)),tokens=1+rng()%512,np=(tokens+3)/4,nl=(tokens+leaf-1)/leaf;
        std::vector<int32_t> map(np,-1);std::vector<unsigned> m(nl);std::set<int32_t> ss;
        for(int i=0;i<np;++i)if(rng()%3==0)map[i]=0;
        for(auto& x:m)x=rng()%2?1u<<(rng()%16):0;
        for(int i=0;i<32;++i)ss.insert(rng()%tokens);
        std::vector<int32_t> sel(ss.begin(),ss.end());
        p.table=map.data();p.logical_pages=np;
        d={m.data(),sel.data(),step,&status,nl,leaf,tokens,t%2?0.1f:0.f};
        assert(demand_shape(d,tokens,int(sel.size())));
        for(int pg=0;pg<np;++pg){
            bool expect=false;
            for(int i=pg*4;i<std::min(tokens,pg*4+4);++i)
                if(m[i/leaf]&&(d.lambda>0||ss.count(i)))expect=true;
            assert(required(d,pg,tokens,int(sel.size()))==expect);
            assert(candidate(d,p,pg,tokens-1,int(sel.size()))==(expect&&pg<(tokens-1)/4&&map[pg]==-1));
        }
    }
    std::cout<<"PASS: 128 page-demand cases, all layouts and tier boundaries\n";
}
