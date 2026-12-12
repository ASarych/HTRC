"""Explicit, process-local entry point; does not edit ComfyUI files."""
from functools import wraps
from kv64_stage import make

def install(runtime):
    """Install after native HTRC runtime initialization, before sampling."""
    native = runtime.flat_attention_bthd
    if getattr(native, '_kv64plus_lab', False):
        raise RuntimeError('KV64plus already installed')
    optimized = make(runtime, stats=True, direct=True)

    @wraps(native)
    def checked(*args, **kwargs):
        if (len(args) != 3 or any(x.shape != (1, 56, 30889, 128) for x in args)
            or kwargs.get('tiles') != 64 or kwargs.get('mode') != 'fast'
            or kwargs.get('heads') != 56 or kwargs.get('query_staging') != 'view_copy'
            or kwargs.get('kv_staging') != 'gather' or not kwargs.get('workspace')):
            raise ValueError('KV64plus requires the validated H3 480p10s Flat geometry')
        return optimized(*args, **kwargs)
    checked._kv64plus_lab = True
    runtime.flat_attention_bthd = checked
    return native
