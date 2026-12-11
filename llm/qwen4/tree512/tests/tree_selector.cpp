#include "../source/tree_selector.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace htrc_tree;
int main(){
    std::mt19937 rng(73);
    std::vector<Node> v;
    Heap h{}; 
    for(int i=0;i<C;++i){
        Node x{i%8,i,float(rng()%32)};
        v.push_back(x);h.push(x);
    }
    std::sort(v.begin(),v.end(),better);
    for(auto x:v){auto p=h.pop();assert(x.index==p.index);}
    assert(h.size==0);
    for(int n:{1,63,64,511,512,513,575,576,577,8192,16384,130816,261888,1048576}){
        assert(count(n)==std::min(n,B));
        if(n<=B)continue;
        for(int k=0;k<=R;++k){
            int a[R]={},ids[B]={};
            for(int i=0;i<k;++i)a[i]=(i%2==0)?i/2:remote_leaves(n)-1-i/2;
            const std::vector<int> initial(a,a+k);
            finish(a,k,n,ids);
            assert(ids[0]>=0 && ids[B-1]==n-1);
            for(int i=1;i<B;++i)assert(ids[i-1]<ids[i]);
            for(auto i:initial)assert(std::binary_search(ids,ids+B,i*L));
            for(int i=0;i<L;++i)assert(ids[R*L+i]==n-L+i);
        }
        // Prefix decomposition fits the queue and contains no open/partial node.
        int span=L,end=remote_leaves(n)*L,start=0,nodes=0;
        while(span<=n/F)span*=F;
        for(;span>=L;span/=F){
            int level_count=0;
            while(start+span<=end){assert(start%span==0);start+=span;++level_count;}
            assert(level_count<F);nodes+=level_count;
        }
        assert(start==end && nodes+3*E<=C);
    }
    puts("PASS: priority order; 14 context boundaries; budget, fallback, unique sorted causal IDs and prefix cover");
}
