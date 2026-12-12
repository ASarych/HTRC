"""Specialize contiguous head selection in the loaded Flat module for this process."""
import inspect
import functools

def install(rt):
    original=rt.batch.prepare_gpu_head_kv_cache
    if getattr(original,'_slice_installed',False):
        return
    # Keep the installed quantizer, validation, cache lifetime and identity checks.
    source=inspect.getsource(original)
    pos='pos=torch.tensor(indices,device=ksrc.device,dtype=torch.long)'
    gather='return capture[name][:nkeys].index_select(\n                1,pos\n            )'
    if source.count(pos)!=1 or source.count(gather)!=1:
        raise RuntimeError('Unrecognized Flat KV packing code')
    source=source.replace(pos,'pos=slice(indices[0],indices[0]+len(indices))')
    source=source.replace(gather,'return capture[name][:nkeys,pos,:]')
    ns=dict(vars(rt.batch))
    exec(compile(source,'<Flat contiguous KV>','exec'),ns)
    sliced=ns[original.__name__]
    @functools.wraps(original)
    def prepare(capture,raw_heads,triton_module,*,native_direct=False):
        seq=capture.get('raw_head_index')
        use_slice=(not native_direct and isinstance(seq,(tuple,list)) and len(raw_heads)>0
                   and list(seq)==list(range(len(seq)))
                   and list(raw_heads)==list(range(raw_heads[0],raw_heads[0]+len(raw_heads))))
        fn=sliced if use_slice else original
        if use_slice:prepare.hits+=1
        return fn(capture,raw_heads,triton_module,native_direct=native_direct)
    prepare.hits=0
    prepare._slice_installed=True
    tail=rt.shared._tail
    @functools.wraps(tail)
    def pick(capture,positions):
        if not positions or list(positions)!=list(range(positions[0],positions[0]+len(positions))):
            return tail(capture,positions)
        n=capture['k_khd'].shape[0]%16
        if not n:return None
        start=positions[0]
        return tuple(capture[key][-n:,start:start+len(positions),:].permute(1,0,2).contiguous()
                     for key in ('k_khd','v_khd'))
    rt.batch.prepare_gpu_head_kv_cache=prepare
    rt.shared._tail=pick
