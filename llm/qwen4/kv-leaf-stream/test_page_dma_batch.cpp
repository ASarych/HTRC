#include "page_dma_batch.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <vector>
using namespace htrc_page_dma;
int main(){
    assert(batch_mode(nullptr)==0&&batch_mode("0")==0&&batch_mode("1")==1&&batch_mode("2")==2);
    assert(batch_mode("10")==0&&batch_mode("bad")==0&&batch_mode("")==0);
    constexpr int cap=512,slots=256;
    std::vector<uint8_t> a(cap*16),b(cap*32),x(slots*16),y(slots*32);
    for(size_t i=0;i<a.size();++i)a[i]=uint8_t(i%251);
    for(size_t i=0;i<b.size();++i)b[i]=uint8_t((i*7)%253);
    Plane planes[]={{a.data(),a.data(),x.data(),16},{b.data(),b.data(),y.data(),32}};
    Stats s{};int calls=0;
    auto emit=[&](const Copy* cp,int n,Stats& st){
        assert(n>=1&&n<=batch_limit);++calls;++st.submissions;
        for(int i=0;i<n;++i)std::memcpy(cp[i].dst,cp[i].cpu,cp[i].bytes);
        return true;
    };
    auto run=[&](const std::vector<int32_t>& ids){
        calls=0;assert(visit(planes,2,ids.data(),int(ids.size()),cap,slots,emit,s));
        size_t runs=0;
        for(size_t i=0;i<ids.size();++i){
            if(i==0||ids[i]!=ids[i-1]+1)++runs;
            assert(std::memcmp(x.data()+i*16,a.data()+ids[i]*16,16)==0);
            assert(std::memcmp(y.data()+i*32,b.data()+ids[i]*32,32)==0);
        }
        assert(s.pages==ids.size()&&s.runs==runs&&s.copies==2*runs&&s.bytes==48*ids.size());
        assert(s.submissions==uint64_t(calls)&&calls==int((2*runs+batch_limit-1)/batch_limit));
    };
    run({});run({0});run({0,1,2,7,8,511});
    std::vector<int32_t> sparse;for(int i=0;i<cap;i+=2)sparse.push_back(i);run(sparse);
    for(auto bad:{std::vector<int32_t>{0,0},std::vector<int32_t>{2,1},std::vector<int32_t>{-1},std::vector<int32_t>{cap}}){
        calls=0;assert(!visit(planes,2,bad.data(),int(bad.size()),cap,slots,emit,s)&&calls==0);
    }
    auto invalid=planes[1];planes[1].stage=x.data();calls=0;
    assert(!visit(planes,2,sparse.data(),1,cap,slots,emit,s)&&calls==0);planes[1]=invalid;
    calls=0;assert(!visit(planes,2,sparse.data(),int(sparse.size()),cap,slots,
        [&](const Copy*,int,Stats&){++calls;return false;},s)&&calls==1&&s.pages==0);
    std::mt19937 rng(19);
    for(int t=0;t<128;++t){std::set<int32_t> ids;int n=rng()%slots;for(int j=0;j<n;++j)ids.insert(rng()%cap);run({ids.begin(),ids.end()});}
    std::cout<<"PASS: 128 generated lists plus boundaries, byte coverage, batching and error-stop\n";
}
