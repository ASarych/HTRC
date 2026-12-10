#pragma once
#include <cmath>
#include <cstdlib>
#include <string>

// One registration list supplies both request validation and CUDA factories.
// New implementations add one entry and implement the corresponding interface.
#define HTRC_SELECTOR_MODULES(X) \
    X(native, NativeSelector) \
    X(tree, TreeSelector)
#define HTRC_OPERATOR_MODULES(X) \
    X(native, NativeOperator, false, false) \
    X(tree_first, TreeFirstOperator, true, true) \
    X(dense, DenseOperator, false, false) \
    X(multipole_zero, ZeroAnchorOperator, true, true)

namespace htrc_modules {
struct OperatorSpec { const char* name; bool lambda; bool rho; };
inline constexpr const char* selectors[]={
#define HTRC_ENTRY(name, cls) #name,
    HTRC_SELECTOR_MODULES(HTRC_ENTRY)
#undef HTRC_ENTRY
};
inline constexpr OperatorSpec operators[]={
#define HTRC_ENTRY(name, cls, lam, rho) {#name,lam,rho},
    HTRC_OPERATOR_MODULES(HTRC_ENTRY)
#undef HTRC_ENTRY
};
inline bool selector_exists(const std::string& n){
    for(auto p:selectors)if(n==p)return true;
    return false;
}
inline const OperatorSpec* operator_spec(const std::string& n){
    for(const auto& p:operators)if(n==p.name)return &p;
    return nullptr;
}
struct Plan {
    std::string selector="native",op="native";
    bool probe=false,replace=false,decode=false;
    float lambda=0.f,rho=1.f;
    bool experimental()const{return probe||replace;}
    bool operator==(const Plan& p)const{
        return selector==p.selector&&op==p.op&&probe==p.probe&&replace==p.replace&&decode==p.decode&&lambda==p.lambda&&rho==p.rho;
    }
};
struct Request {
    std::string preset="native",index,op,error;
    float lambda=0.f,rho=1.f;
    bool preset_set=false,index_set=false,op_set=false,lambda_set=false,rho_set=false;
    bool experimental()const{return preset!="native";}
    const char* name()const{return preset.c_str();}
    static bool number(const std::string& s,float& out){
        if(s.empty())return false;
        char* end=nullptr;float f=std::strtof(s.c_str(),&end);
        if(end==s.c_str()||*end||!std::isfinite(f))return false;
        out=f;return true;
    }
    bool consume(const std::string& key,const std::string& value){
        auto set=[&](bool& used,std::string& dst){if(used||value.empty())error="invalid or duplicate "+key;else dst=value;used=true;};
        if(key=="attention"){set(preset_set,preset);return true;}
        if(key=="attn_index"){set(index_set,index);return true;}
        if(key=="attn_op"){set(op_set,op);return true;}
        if(key=="htrc_lambda"){
            if(lambda_set||!number(value,lambda)||lambda<=0.f||lambda>1.f)error="htrc_lambda must be finite in (0,1]";
            lambda_set=true;return true;
        }
        if(key=="htrc_rho"){
            if(rho_set||!number(value,rho)||rho<0.f)error="htrc_rho must be finite and nonnegative";
            rho_set=true;return true;
        }
        if(key.rfind("attn_",0)==0||key.rfind("htrc_",0)==0){error="unknown attention option "+key;return true;}
        return false;
    }
    bool resolve(Plan& out,std::string& why)const{
        auto reject=[&](const std::string& s){why=s;return false;};
        if(!error.empty())return reject(error);
        Plan p;
        if(preset!="custom"&&(index_set||op_set))return reject("attn_index/attn_op require attention=custom");
        if(preset=="native"){}
        else if(preset=="htrc_decode"||preset=="htrc_decode_exact"){p.op="tree_first";p.decode=true;}
        else if(preset=="check"){p.selector="tree";p.op="tree_first";p.probe=true;}
        else if(preset=="htrc_index"){p.selector="tree";p.probe=true;}
        else if(preset=="htrc"||preset=="htrc_tree"){p.selector="tree";p.op="tree_first";p.probe=true;p.replace=true;}
        else if(preset=="dense"){p.op="dense";p.probe=true;p.replace=true;}
        else if(preset=="multipole_zero"){p.op="multipole_zero";p.probe=true;p.replace=true;}
        else if(preset=="custom"){
            if(!index_set||!op_set)return reject("custom requires attn_index and attn_op");
            p.selector=index;p.op=op;p.probe=true;p.replace=p.op!="native";
        }else return reject("unknown/unavailable attention preset: "+preset);
        const auto* spec=operator_spec(p.op);
        if(!selector_exists(p.selector)||!spec)return reject("unknown/unavailable attention module");
        if(preset=="custom"&&p.selector=="native"&&p.op=="native")return reject("use attention=native for the unmodified path");
        const bool need_lambda=(p.replace||preset=="htrc_decode")&&spec->lambda;
        if(need_lambda!=lambda_set)return reject(need_lambda?"operator requires htrc_lambda":"operator does not accept htrc_lambda");
        if(rho_set&&!spec->rho)return reject("operator does not accept htrc_rho");
        p.lambda=p.op=="dense"?1.f:lambda;p.rho=rho;
        out=p;why.clear();return true;
    }
    bool validate(std::string& why)const{Plan p;return resolve(p,why);}
};
inline thread_local const Request* active=nullptr;
class Scope {
    const Request* previous_;
public:
    explicit Scope(const Request& r):previous_(active){active=&r;}
    ~Scope(){active=previous_;}
    Scope(const Scope&)=delete;Scope& operator=(const Scope&)=delete;
};
} // namespace htrc_modules
