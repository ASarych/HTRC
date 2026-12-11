#include "attention_modules.hpp"
#include <cassert>
#include <iostream>
using namespace htrc_modules;
int main(){
    std::string why;Plan p,base;Request r;
    assert(r.resolve(base,why)&&!r.experimental()&&!base.experimental());
    Request alias;alias.consume("attention","qsa");
    assert(alias.resolve(p,why)&&p==base&&!alias.experimental());
    Request plus;plus.consume("attention","qsa_plus");
    assert(plus.resolve(p,why)&&p.decode&&p.qsa_plus&&!p.experimental()&&p.op=="native"&&p.selector=="native");
    auto defaults=p;
    plus.consume("attn_prefetch_lead","3");plus.consume("attn_prefetch_pages","64");
    assert(plus.resolve(p,why)&&p.qsa_options.lead==3&&p.qsa_options.pages==64&&!(defaults==p));
    Request bad;bad.consume("attention","qsa_plus");bad.consume("htrc_lambda","0.1");
    assert(!bad.resolve(p,why));
    Request unused;unused.consume("attn_prefetch_pages","16");assert(!unused.resolve(p,why));
    Request stream;stream.consume("attention","htrc_stream");assert(!stream.resolve(p,why));
    stream.consume("htrc_lambda","0.125");assert(stream.resolve(p,why)&&p.stream_v2&&p.decode&&!p.qsa_plus&&!p.qsa_options.dma);
    Request dma;dma.consume("attention","htrc_plus");assert(!dma.resolve(p,why));
    dma.consume("htrc_lambda","0.125");dma.consume("attn_prefetch_pages","64");
    assert(dma.resolve(p,why)&&p.stream_v2&&p.qsa_options.dma&&p.qsa_options.pages==64);
    Request sx;sx.consume("attention","htrc_stream_exact");
    assert(sx.resolve(p,why)&&p.stream_v2&&p.lambda==0&&!p.qsa_options.dma);
    sx.consume("attn_prefetch_transport","dma");assert(sx.resolve(p,why)&&p.qsa_options.dma);
    Request wrong;wrong.consume("attention","htrc_plus");wrong.consume("htrc_lambda","0.125");
    wrong.consume("attn_prefetch_transport","uva");assert(!wrong.resolve(p,why));
    Request lead;lead.consume("attention","htrc_plus");lead.consume("htrc_lambda","0.125");
    lead.consume("attn_prefetch_lead","2");assert(!lead.resolve(p,why));
    Request unused_budget;unused_budget.consume("attention","htrc_stream_exact");
    unused_budget.consume("attn_prefetch_pages","64");assert(!unused_budget.resolve(p,why));
    Request tree;tree.consume("attention","htrc_decode");assert(!tree.resolve(p,why));
    tree.consume("htrc_lambda","0.2");assert(tree.resolve(p,why)&&p.decode&&!p.qsa_plus&&p.op=="tree_first");
    Request exact;exact.consume("attention","htrc_decode_exact");assert(exact.resolve(p,why)&&p.lambda==0);
    Request invalid;invalid.consume("attention","qsa_plus");invalid.consume("attn_prefetch_mib","257");assert(!invalid.resolve(p,why));
    { Scope s(plus);assert(active==&plus);{Scope inner(tree);assert(active==&tree);}assert(active==&plus); }
    assert(active==nullptr);assert(r.resolve(p,why)&&p==base);
    std::cout<<"PASS: existing registry QSA alias/QSA+ and HTRC V1/V2 gates, options and request isolation\n";
}
