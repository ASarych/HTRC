#include "graph_qsa_policy.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
#include <set>
#include <vector>
using namespace qsa_graph_policy;
int main(){
    assert(sealed_pages(0,100)==0&&sealed_pages(3,100)==0&&sealed_pages(4,100)==1);
    assert(sealed_pages(7,100)==1&&sealed_pages(8,100)==2);
    assert(sealed_pages(-1,100)==0&&sealed_pages(404,100)==0);
    assert(prediction_cells(0)==1&&prediction_width(4096)==2051);
    assert(settings(2,128,64)&&!settings(0,128,64)&&!settings(1,514,64));
    std::mt19937 rng(17);
    for(int t=0;t<3000;++t){
        int cap=1+rng()%2048,pos=rng()%(4*cap),n=sealed_pages(pos,cap),budget=1+rng()%513;
        std::set<int> cells,expected;std::vector<int> map(cap,-1),got;
        for(int i=0;i<cap;++i)if(rng()%3==0)map[i]=i;
        for(int j=0;j<2051;++j)cells.insert(rng()%(pos+1));
        for(int c:cells)if(c/4<n&&map[c/4]==-1)expected.insert(c/4);
        int prev=-1;
        for(int c:cells){if(eligible(c,prev,n,map[c/4])&&int(got.size())<budget)got.push_back(c/4);prev=c;}
        std::vector<int> ref(expected.begin(),expected.end());if(int(ref.size())>budget)ref.resize(budget);
        assert(got==ref);
    }
    std::cout<<"PASS: 3000 randomized sealed-prefix and page admission cases\n";
}
