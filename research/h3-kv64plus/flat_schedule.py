import types

def build(rt,local_vb=False,slice_kv=False):
    """Isolate experimental functions. Keep installed planner, kernels and allocator."""
    tr=rt._triton()
    kernel=tr
    scope=dict(vars(rt),_triton=lambda:kernel)
    if slice_kv:
        import kv_slice
        stage=types.SimpleNamespace(batch=types.SimpleNamespace(**vars(rt.batch)),
                                    shared=types.SimpleNamespace(**vars(rt.shared)))
        kv_slice.install(stage)
        scope.update(batch=stage.batch,shared=stage.shared)
    f=rt.flat_attention_bthd
    g=types.FunctionType(f.__code__,scope,f.__name__,f.__defaults__)
    g.__kwdefaults__=f.__kwdefaults__
    return g
