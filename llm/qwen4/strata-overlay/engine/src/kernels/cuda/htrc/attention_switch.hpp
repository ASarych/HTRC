#pragma once
// Per-request control only. This is not a CUDA Graph mode selector.
#include <cmath>
#include <cstdlib>
#include <string>

namespace htrc_control {
enum class Mode { native, check, htrc };

struct Request {
    Mode mode=Mode::native;
    float lambda=0.f,rho=1.f;
    bool mode_set=false,lambda_set=false,rho_set=false;
    std::string error;

    bool experimental() const { return mode!=Mode::native; }
    const char* name() const {
        return mode==Mode::native?"native":mode==Mode::check?"check":"htrc";
    }
    static bool number(const std::string& text,float& out) {
        if(text.empty())return false;
        char* end=nullptr;
        float f=std::strtof(text.c_str(),&end);
        if(end==text.c_str()||*end||!std::isfinite(f))return false;
        out=f;return true;
    }
    bool consume(const std::string& key,const std::string& value) {
        if(key=="attention"){
            if(mode_set)error="duplicate attention";
            else if(value=="native")mode=Mode::native;
            else if(value=="check")mode=Mode::check;
            else if(value=="htrc")mode=Mode::htrc;
            else error="attention must be native, check or htrc";
            mode_set=true;return true;
        }
        if(key=="htrc_lambda"){
            if(lambda_set||!number(value,lambda)||lambda<=0.f||lambda>1.f)
                error="htrc_lambda must be a single finite number in (0,1]";
            lambda_set=true;return true;
        }
        if(key=="htrc_rho"){
            if(rho_set||!number(value,rho)||rho<0.f)
                error="htrc_rho must be a single finite nonnegative number";
            rho_set=true;return true;
        }
        return false;
    }
    bool validate(std::string& why) const {
        if(!error.empty()){why=error;return false;}
        if(mode==Mode::htrc&&!lambda_set){why="htrc requires htrc_lambda";return false;}
        if(mode!=Mode::htrc&&lambda_set){why="htrc_lambda requires attention=htrc";return false;}
        if(mode==Mode::native&&rho_set){why="htrc_rho requires check or htrc";return false;}
        return true;
    }
};
// One direct synchronous prefill call per research request. Scope lives on
// the calling thread, restores on all exits, and does not mutate environment.
inline thread_local const Request* active=nullptr;
class Scope {
    const Request* previous_;
public:
    explicit Scope(const Request& r):previous_(active){active=&r;}
    ~Scope(){active=previous_;}
    Scope(const Scope&)=delete;
    Scope& operator=(const Scope&)=delete;
};
} // namespace htrc_control
