#pragma once
namespace htrc_tree {
#ifdef __CUDACC__
#define HTRC_HD __host__ __device__
#else
#define HTRC_HD
#endif
inline constexpr int L=64,F=4,B=512,R=7,E=128,C=3*(16+E);
struct Node {int level,index; float score;};
HTRC_HD inline bool better(Node a,Node b){
    return a.score>b.score || (a.score==b.score &&
        (a.level<b.level || (a.level==b.level && a.index>b.index)));
}
struct Heap {
    Node a[C]; int size;
    HTRC_HD void push(Node n){
        int i=size++;
        while(i && better(n,a[(i-1)/2])){a[i]=a[(i-1)/2];i=(i-1)/2;}
        a[i]=n;
    }
    HTRC_HD Node pop(){
        Node top=a[0],n=a[--size];
        if(!size)return top;
        int i=0;
        while(2*i+1<size){
            int c=2*i+1;
            if(c+1<size && better(a[c+1],a[c]))++c;
            if(!better(a[c],n))break;
            a[i]=a[c];i=c;
        }
        a[i]=n;return top;
    }
};
HTRC_HD inline int count(int n){return n<B?n:B;}
HTRC_HD inline int remote_leaves(int n){return (n-L)/L;}
HTRC_HD inline bool contains(const int* a,int k,int x){
    for(int i=0;i<k;++i)if(a[i]==x)return true;
    return false;
}
// Deterministic budget-cap fallback, then emit causal, unique, sorted IDs.
HTRC_HD inline void finish(int* a,int k,int n,int* ids){
    for(int l=remote_leaves(n)-1;k<R;--l)if(!contains(a,k,l))a[k++]=l;
    for(int i=1;i<R;++i){int v=a[i],j=i;while(j&&a[j-1]>v){a[j]=a[j-1];--j;}a[j]=v;}
    for(int i=0;i<R*L;++i)ids[i]=a[i/L]*L+i%L;
    for(int i=0;i<L;++i)ids[R*L+i]=n-L+i;
}
#undef HTRC_HD
}
