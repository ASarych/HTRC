#pragma once
#include <string>

namespace htrc_modules {
struct GraphQsaOptions {
    int lead=2,pages=128,mib=64;
    bool lead_set=false,pages_set=false,mib_set=false,transport_set=false,dma=false;
    bool specified()const{return lead_set||pages_set||mib_set||transport_set;}
    bool operator==(const GraphQsaOptions& x)const{
        return lead==x.lead&&pages==x.pages&&mib==x.mib&&dma==x.dma;
    }
    static bool integer(const std::string& v,int maximum,int& out){
        if(v.empty())return false;
        int n=0;
        for(char ch:v){
            if(ch<'0'||ch>'9')return false;
            int d=ch-'0';
            if(n>maximum/10||(n==maximum/10&&d>maximum%10))return false;
            n=n*10+d;
        }
        if(n<1)return false;
        out=n;return true;
    }
    bool consume(const std::string& key,const std::string& value,std::string& error){
        auto set=[&](bool& used,int& dst,int maximum){
            if(used||!integer(value,maximum,dst))error="invalid or duplicate "+key;
            used=true;
        };
        if(key=="attn_prefetch_lead"){set(lead_set,lead,4);return true;}
        if(key=="attn_prefetch_pages"){set(pages_set,pages,513);return true;}
        if(key=="attn_prefetch_mib"){set(mib_set,mib,256);return true;}
        if(key=="attn_prefetch_transport"){
            if(transport_set||(value!="uva"&&value!="dma"))error="invalid or duplicate "+key;
            else dma=value=="dma";
            transport_set=true;return true;
        }
        return false;
    }
    bool valid()const{return lead>=1&&lead<=4&&pages>=1&&pages<=513&&mib>=1&&mib<=256;}
};
} // namespace htrc_modules
