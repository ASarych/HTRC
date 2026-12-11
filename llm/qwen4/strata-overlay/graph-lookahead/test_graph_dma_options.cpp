#include "graph_qsa_options.hpp"
#include <cassert>
#include <iostream>
using htrc_modules::GraphQsaOptions;
int main(){
    GraphQsaOptions base, a, b, c;
    std::string err;
    assert(!base.dma&&!base.specified());
    assert(a.consume("attn_prefetch_transport","dma",err)&&err.empty()&&a.dma&&a.specified());
    assert(a.valid()&&!(a==base));
    assert(b.consume("attn_prefetch_transport","uva",err)&&err.empty()&&!b.dma&&b==base);
    assert(a.consume("attn_prefetch_transport","uva",err)&&!err.empty()&&a.dma);
    err.clear();
    assert(c.consume("attn_prefetch_transport","auto",err)&&!err.empty()&&!c.dma);
    std::cout<<"PASS: explicit DMA/UVA option, duplicate/invalid refusal, default unchanged\n";
}
