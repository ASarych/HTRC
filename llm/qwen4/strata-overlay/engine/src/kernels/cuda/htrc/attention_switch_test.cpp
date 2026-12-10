#include "attention_switch.hpp"
#include <cassert>
#include <iostream>
#include <thread>
using namespace htrc_control;

int main(){
    std::string err;
    Request a,b,c;
    assert(a.validate(err)&&!a.experimental());
    assert(b.consume("attention","check")&&b.validate(err)&&b.experimental());
    assert(c.consume("attention","htrc")&&!c.validate(err));
    assert(c.consume("htrc_lambda","0.1")&&c.validate(err));
    assert(c.consume("htrc_rho","2")&&c.validate(err));
    assert(!c.consume("temperature","0.8"));
    assert(active==nullptr);
    {
        Scope s(a);assert(active==&a);
        {Scope s2(c);assert(active==&c);}
        assert(active==&a);
        std::thread other([]{assert(active==nullptr);});other.join();
    }
    assert(active==nullptr);
    {
        Scope s(b);assert(active==&b);
    }
    assert(active==nullptr);
    for(const char* bad:{"","nan","inf","0","-1","1.1","0.1x"}){
        Request r;r.consume("attention","htrc");r.consume("htrc_lambda",bad);
        assert(!r.validate(err));
    }
    {Request r;r.consume("attention","bad");assert(!r.validate(err));}
    {Request r;r.consume("attention","check");r.consume("attention","native");assert(!r.validate(err));}
    {Request r;r.consume("htrc_lambda","0.1");assert(!r.validate(err));}
    {Request r;r.consume("attention","htrc");r.consume("htrc_lambda","0.1");r.consume("htrc_lambda","0.2");assert(!r.validate(err));}
    {Request r;r.consume("attention","check");r.consume("htrc_rho","-1");assert(!r.validate(err));}
    {Request r;r.consume("htrc_rho","0");assert(!r.validate(err));}
    std::cout<<"PASS request parsing, scoped mode restoration and thread isolation\n";
}
