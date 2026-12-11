#include "stream_capacity.hpp"
#include <algorithm>
#include <cassert>
#include <iomanip>
#include <iostream>
#include <vector>
using namespace htrc_stream_capacity;
int main(){
    constexpr size_t row=bytes_per_partition<16,256>();
    for(int cells:{1,63,64,65,32768,32769,131072,262144,530000,1048576}){
        const int leaves=leaf_count(cells,64);
        const size_t fixed=fixed_bytes<64,4,2,16,256>(cells);
        const int best=choose_scratch<64,4,2,16,256>(cells,SIZE_MAX,256);
        assert(best==std::min(256,leaves));
        assert((choose_scratch<64,4,2,16,256>(cells,fixed+row-1,256)==0));
        assert((choose_scratch<64,4,2,16,256>(cells,fixed+row,256)==1));
        for(int scratch:{1,3,17,best}){
            auto p=partition(cells,64,scratch);
            assert(p.groups>=1&&p.groups<=scratch&&p.span>=1);
            std::vector<int> count(leaves,0);
            for(int i=0;i<p.groups;++i)
                for(int j=i*p.span;j<std::min(leaves,(i+1)*p.span);++j)++count[j];
            assert(std::all_of(count.begin(),count.end(),[](int n){return n==1;}));
        }
        const size_t before=fixed+size_t(leaves)*row,after=fixed+size_t(best)*row;
        assert(after<=before);
        if(cells>=32768)std::cout<<cells<<" cells: "<<std::fixed<<std::setprecision(2)
            <<before/1048576.0<<" -> "<<after/1048576.0<<" MiB per L64 layer\n";
    }
    assert(partition(0,64,256).groups==0&&partition(64,64,0).groups==0);
    std::cout<<"PASS: context boundaries, partition coverage, byte budget and low-memory fallback\n";
}
