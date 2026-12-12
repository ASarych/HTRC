"""Opt-in H3 Flat KV64 research variant; expects pinned upstream source."""
import inspect
import linecache

import torch
from flat_schedule import build

def change(src, a, b):
    if src.count(a) != 1:
        raise RuntimeError('Unexpected installed source: ' + a)
    return src.replace(a, b)

def compile_local(fn, src, env, tag=''):
    path = '<kv64_' + fn.__name__ + tag + '>'
    linecache.cache[path] = (len(src), None, src.splitlines(True), path)
    exec(compile(src, path, 'exec'), env)
    return env[fn.__name__]

def make(rt, stats=False, direct=False):
    f = build(rt, slice_kv=True)
    env = f.__globals__
    b = env['batch']
    if stats:
        p = b.prepare_batched_head_states
        src = change(inspect.getsource(p), 'BT,BL=16,4', 'BT,BL=(32,1) if centers==64 else (16,4)')
        b.prepare_batched_head_states = compile_local(p, src, dict(p.__globals__))
    if not direct:
        return f
    tr = rt._triton()
    op = tr._merge_tail_kernel.fn
    src = change(inspect.getsource(op), 'OUT, ntail, scale,', 'OUT, ntail, scale, valid, row_stride,')
    src = change(src, '    tl.store(OUT + (t * T + r)[:, None] * D + d[None, :],\n             num / tl.maximum(den, 1.0e-30)[:, None])', '    row = (t % BATCH_TILES_PER_HEAD) * T + r\n    ix = row * row_stride + head * D\n    tl.store(OUT + ix[:, None] + d[None, :],\n             num / tl.maximum(den, 1.0e-30)[:, None], mask=row[:,None] < valid)')
    kernel = compile_local(op, src, dict(vars(tr)))

    def store(st, cfg, parts, tails, dst):
        q = st['Q']
        h, n, t, d = q.shape
        if (t, d) != (64, 128) or cfg['splits'] != 4 or st['_direct_q'] or (dst.dtype != torch.bfloat16) or (dst.stride()[1:] != (128, 1)) or (dst.shape[1] != h) or (not 0 < dst.shape[0] <= n * t) or (tails is None) or (len(tails) != 2) or (not all((z.shape == (h, 9, d) and z.is_contiguous() and (z.dtype == torch.bfloat16) for z in tails))):
            raise ValueError('Unsupported direct merge geometry')
        kernel[h * n, 2](parts['pm'], parts['pl'], parts['acc'], q, *tails, dst, 9, 1 / d ** 0.5, dst.shape[0], dst.stride(0), NS=4, T=t, R=32, D=d, DOT=1, PREC='tf32', BATCH_TILES_PER_HEAD=n, BATCH_TAIL_ROWS=9, num_warps=4)
    src = inspect.getsource(f)
    start = src.index('                    merged,_=batch.launch_prepared_merge_batch(')
    end = src.index('                    del selected,merged,parts,states,view,src,active_ws', start)
    src = src[:start] + '                    store(states,cfg,parts,tails,out[qi:qe,begin:end,:])\n                    phase_end(stage)\n                    del parts,states,view,src,active_ws\n' + src[src.index('\n', end) + 1:]
    return compile_local(f, src, dict(env, store=store))
