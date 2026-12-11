#include "graph_qsa_options.hpp"
#include <cassert>
#include <iostream>
#include <random>
using htrc_modules::GraphQsaOptions;
int main(){
    GraphQsaOptions a,b;std::string err;
    assert(a==b&&a.valid()&&!a.specified());
    assert(a.consume("attn_prefetch_lead","4",err)&&err.empty()&&a.lead==4);
    assert(a.consume("attn_prefetch_pages","513",err)&&err.empty()&&a.pages==513);
    assert(a.consume("attn_prefetch_mib","256",err)&&err.empty()&&a.mib==256);
    assert(a.valid()&&a.specified()&&!(a==b));
    assert(a.consume("attn_prefetch_lead","2",err)&&!err.empty()&&a.lead==4);
    err.clear();assert(!b.consume("attention","qsa_plus",err)&&err.empty());
    for(auto v:{"","0","-1","+1","1.0"," 2","2 ","2e0","5","99999999999999999"}){
        int n=31;assert(!GraphQsaOptions::integer(v,4,n)&&n==31);
    }
    std::mt19937 rng(83);
    for(int i=0;i<5000;++i){
        int limit=1+rng()%10000,v=rng()%20001,n=-1;
        bool ok=GraphQsaOptions::integer(std::to_string(v),limit,n);
        assert(ok==(v>=1&&v<=limit));assert(n==(ok?v:-1));
    }
    std::cout<<"PASS: bounded graph QSA options and 5000 random integer cases\n";
}
