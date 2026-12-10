#include "attention_modules.hpp"
#include <cassert>
#include <iostream>
#include <thread>
using namespace htrc_modules;
int main(){
    auto make=[](const char* mode){Request r;assert(r.consume("attention",mode));return r;};
    Plan p;std::string e;
    Request n;assert(n.resolve(p,e)&&!p.experimental());
    auto check=make("check");assert(check.resolve(p,e)&&p.probe&&!p.replace&&p.selector=="tree"&&p.lambda==0);
    auto index=make("htrc_index");assert(index.resolve(p,e)&&p.op=="native"&&!p.replace);
    auto tree=make("htrc");assert(!tree.resolve(p,e));tree.consume("htrc_lambda","0.1");assert(tree.resolve(p,e)&&p.replace&&p.op=="tree_first");
    auto alias=make("htrc_tree");alias.consume("htrc_lambda","0.1");Plan a;assert(alias.resolve(a,e)&&a==p);
    auto dense=make("dense");assert(dense.resolve(p,e)&&p.replace&&p.selector=="native"&&p.lambda==1);
    auto zero=make("multipole_zero");zero.consume("htrc_lambda","0.1");assert(zero.resolve(p,e)&&p.op=="multipole_zero");
    auto custom=make("custom");custom.consume("attn_index","native");custom.consume("attn_op","tree_first");custom.consume("htrc_lambda","0.2");assert(custom.resolve(p,e)&&p.selector=="native"&&p.op=="tree_first"&&p.replace);
    auto custom_index=make("custom");custom_index.consume("attn_index","tree");custom_index.consume("attn_op","native");assert(custom_index.resolve(p,e)&&!p.replace);
    for(auto mode:{"htrc_curvature","htrc_dipole","htrc_full","htrc_flat","unknown"})assert(!make(mode).resolve(p,e));
    for(auto bad:{"nan","inf","0","-1","1.1","0.2x"}){auto r=make("htrc");r.consume("htrc_lambda",bad);assert(!r.resolve(p,e));}
    {auto r=make("dense");r.consume("htrc_lambda","0.1");assert(!r.resolve(p,e));}
    {auto r=make("native");r.consume("attn_index","tree");assert(!r.resolve(p,e));}
    {auto r=make("custom");r.consume("attn_index","tree");r.consume("attn_op","dipole");assert(!r.resolve(p,e));}
    {auto r=make("check");r.consume("htrc_rank","8");assert(!r.resolve(p,e));}
    {auto r=make("check");r.consume("attention","native");assert(!r.resolve(p,e));}
    {auto r=make("check");r.consume("htrc_rho","1");r.consume("htrc_rho","2");assert(!r.resolve(p,e));}
    assert(active==nullptr);{Scope s(tree);assert(active==&tree);{Scope t(n);assert(active==&n);}assert(active==&tree);std::thread t([]{assert(active==nullptr);});t.join();}assert(active==nullptr);
    std::cout<<"PASS module registry, presets, custom combinations, fail-closed options and request isolation\n";
}
