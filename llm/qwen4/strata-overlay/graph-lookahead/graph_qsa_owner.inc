// Included inside namespace strata::core after existing HTRC decode owner.
// Graphs borrow the stage buffers; destroy window execs before freeing them.
#ifdef STRATA_HTRC_PREFILL
namespace {
struct QsaPlusOwner {
    std::vector<strata::kernels::GraphQsaStage*> owned,source,target;
    size_t bytes=0;
    bool dma=false;
    ~QsaPlusOwner(){for(auto* a:owned)strata::kernels::graph_qsa_destroy(a);}
};
bool graph_weight(const WeightRef* w,size_t elements,bool bf16){
    return w&&w->data&&w->resident&&!w->quantized()&&!w->hc_q8&&!w->q8_scale&&
        w->bytes==elements*(bf16?2:4)&&
        (bf16?w->kind==WeightKind::Bf16InF32:
              (w->kind==WeightKind::F32||w->kind==WeightKind::Verbatim));
}
}
#endif

bool Verifier::begin_qsa_plus(int lead,int pages,int mib,bool dma,std::string& err){
#ifdef STRATA_HTRC_PREFILL
    using namespace strata::kernels;
    err.clear();
    if(qsa_plus_||htrc_decode_||!g_||!ss_||!wt_||!cs_||next_||
       lb_!=0||le_!=g_->n_layers||batch_rec_||prelaunched_||fl_active_||
       commit_live_||remote_opt_||peer_||released_.load()||
       !qsa_graph_policy::settings(lead,pages,mib)){
        err="QSA+ needs an idle unsplit single-session verifier and valid options";return false;
    }
#ifdef STRATA_WITH_LOOP
    if(cyclic()||loop_adapter().loaded()){
        err="QSA+ does not support loop/pass remapping";return false;
    }
#endif
    const OnDevice on(device_);
    auto e=cudaStreamSynchronize(cs_);
    if(e!=cudaSuccess){released_.store(true);err=std::string("QSA+ stream not idle: ")+cudaGetErrorString(e);return false;}
    const auto& g=*g_;
    const auto s=shapes_of(g);
    if(s.n_head!=16||s.n_head_kv!=2||s.head_dim!=256||s.page_size!=4||
       s.idx_block!=4||s.idx_n_head!=4||s.idx_dim!=128||s.idx_top_k!=2048||
       cap_!=qsa_graph_policy::max_width||max_blocks_>qsa_graph_policy::max_pages+2){
        err="QSA+ unsupported QSA geometry";return false;
    }
    auto d=std::make_unique<QsaPlusOwner>();d->dma=dma;
    d->source.resize(size_t(g.n_layers),nullptr);
    d->target.resize(size_t(g.n_layers),nullptr);
    d->owned.reserve(size_t(g.n_qsa_layers()));
    const size_t limit=size_t(mib)*1024*1024;
    int qi=0,skipped_early=0;
    for(int64_t l=0;l<g.n_layers;++l){
        if(!is_qsa_layer(g,l))continue;
        const auto& st=ss_->qsa_states[qi++];
        if(st.kv_mode==0)continue;
        if(st.kv_mode!=1){err="QSA+ does not support ring KV";return false;}
        if(l<lead){++skipped_early;continue;}
        if(st.n_pages!=st.map.n_blocks||st.n_slots!=st.map.n_slots||
           st.page_table!=st.map.page_table||st.idx_pooled_rows<max_blocks_||
           st.max_cells<1||st.max_cells>1048576){
            err="QSA+ invalid streamed layer geometry";return false;
        }
        const LayerView v(*wt_,l);
        const auto *wn=need(v,"hc_attn_norm.weight",err),*wd=need(v,"hc_attn_down.weight",err),
                   *wu=need(v,"hc_attn_up.weight",err),*wi=need(v,"hc_attn_inject.weight",err),
                   *wq=need(v,"indexer.q_proj.weight",err),*wqn=need(v,"indexer.q_norm.weight",err);
        const size_t n=size_t(g.n_embd),hc=size_t(g.hc),lr=size_t(g.hc_lr),wide=n*hc;
        if(!graph_weight(wn,wide,false)||!graph_weight(wd,wide*lr,true)||
           !graph_weight(wu,wide*lr,true)||!graph_weight(wi,wide*hc,true)||
           !graph_weight(wq,n*512,true)||!graph_weight(wqn,128,false)){
            err="QSA+ requires resident BF16 target HC/indexer projections and FP32 norms at layer "+std::to_string(l);
            return false;
        }
        GraphQsaWeights w{};
        w.n=int(n);w.hc=int(hc);w.lr=int(lr);w.eps=EPS;
        w.hc_norm=static_cast<const float*>(wn->data);
        w.hc_down=static_cast<const uint16_t*>(wd->data);
        w.hc_up=static_cast<const uint16_t*>(wu->data);
        w.hc_inject=static_cast<const uint16_t*>(wi->data);
        w.index_q=static_cast<const uint16_t*>(wq->data);
        w.index_norm=static_cast<const float*>(wqn->data);
        GraphQsaStage* a=nullptr;
        e=graph_qsa_create(&a,st.map,qsa_attn_pools(st),st.host,qsa_kv_format(st),s,
                           w,st.idx_pooled,st.idx_dead,st.cos_tab,st.sin_tab,
                           int(max_blocks_),pages,limit-d->bytes,dma,
                           st.host_cpu_base,st.host_device_base,st.host_allocation_bytes);
        if(e!=cudaSuccess){err="QSA+ stage layer "+std::to_string(l)+": "+cudaGetErrorString(e);return false;}
        d->owned.push_back(a);d->bytes+=graph_qsa_bytes(a);
        d->source[size_t(l-lead)]=a;d->target[size_t(l)]=a;
    }
    if(qi!=g.n_qsa_layers()||d->owned.empty()){
        err="QSA+ requires at least one eligible streamed QSA layer";return false;
    }
    // Existing graphs contain fixed kernel addresses/arguments. Re-capture
    // only window graphs; the native commit graph has no stage dependency.
    for(auto* tab:{&exec_,&exec_nr_})for(auto& row:*tab)for(auto& ex:row)
        if(ex){e=cudaGraphExecDestroy(ex);if(e!=cudaSuccess){err="QSA+ graph invalidation failed";released_.store(true);return false;}ex=nullptr;}
    for(auto* tab:{&launched_,&launched_nr_})for(auto& row:*tab)for(auto& b:row)b=false;
    std::fprintf(stderr,"QSA+ graph: %zu streamed layers, transport=%s lead=%d pages=%d, stage+scratch=%zu bytes, early layers skipped=%d\n",
                 d->owned.size(),dma?"dma":"uva",lead,pages,d->bytes,skipped_early);
    qsa_plus_=d.release();return true;
#else
    (void)lead;(void)pages;(void)mib;(void)dma;err="QSA+ graph backend unavailable";return false;
#endif
}

void Verifier::end_qsa_plus(){
#ifdef STRATA_HTRC_PREFILL
    if(!qsa_plus_)return;
    const OnDevice on(device_);
    if(cudaStreamSynchronize(cs_)!=cudaSuccess){
        std::fprintf(stderr,"QSA+ cannot safely retire graph owner; aborting poisoned verifier\n");std::abort();
    }
    for(auto* tab:{&exec_,&exec_nr_})for(auto& row:*tab)for(auto& ex:row)
        if(ex){if(cudaGraphExecDestroy(ex)!=cudaSuccess){std::fprintf(stderr,"QSA+ graph destruction failed\n");std::abort();}ex=nullptr;}
    for(auto* tab:{&launched_,&launched_nr_})for(auto& row:*tab)for(auto& b:row)b=false;
    auto* d=static_cast<QsaPlusOwner*>(qsa_plus_);
    if(d->dma){
        uint64_t calls=0,pages=0,runs=0,copies=0,bytes=0,submissions=0,batches=0;
        for(auto* a:d->owned){
            const auto s=strata::kernels::graph_qsa_dma_stats(a);
            calls+=s.calls;pages+=s.pages;runs+=s.runs;copies+=s.copies;bytes+=s.bytes;
            submissions+=s.submissions;batches+=s.batches;
        }
        std::fprintf(stderr,"QSA+ DMA submitted layer_calls=%llu pages=%llu runs=%llu payload_copies=%llu payload_bytes=%llu dma_submissions=%llu batches=%llu\n",
                     (unsigned long long)calls,(unsigned long long)pages,(unsigned long long)runs,
                     (unsigned long long)copies,(unsigned long long)bytes,
                     (unsigned long long)submissions,(unsigned long long)batches);
    }
    delete d;qsa_plus_=nullptr;
#endif
}
