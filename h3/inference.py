"""Step-aware H3 attention inference entry point.

The sampler owns the zero-based denoising step, model, QKV projection/RoPE,
memory admission and decoding. This is not a standalone H3 video runner.
No counter of attention calls is used. No changes to the measured GPU kernel.
"""
from __future__ import annotations

from numbers import Integral


def backend_for_step(checkpoint_family: str, step_index: int) -> str:
    """FastH3 VSA: exactly steps 0 and 1 dense; steps >=2 use Flat HTRC.

    The policy matches the documented eight-step FastH3 Trim comparison.
    Other sampler schedules are not validated by that comparison.
    """
    if checkpoint_family not in ("vsa", "dense"):
        raise ValueError("checkpoint_family must be 'vsa' or 'dense'")
    if isinstance(step_index, bool) or not isinstance(step_index, Integral) or step_index < 0:
        raise ValueError("step_index must be a non-negative integer from the sampler")
    return "dense" if checkpoint_family == "vsa" and step_index < 2 else "htrc"


def _require_video_layout(layout, tokens: int) -> None:
    """Prevent a missing/invalid H3 layout from silently selecting 1D leaves."""
    signature = getattr(layout, "signature", None)
    segments = getattr(layout, "segments", None)
    if getattr(layout, "seq_len", None) != tokens or signature is None or len(signature) < 4 or not segments:
        raise ValueError("VSA HTRC requires the current H3 video token layout")
    t, h, w = map(int, signature[1:4])
    if min(t, h, w) <= 0 or h % 2 or w % 2:
        raise ValueError("Invalid H3 latent grid")
    video_tokens = t * (h // 2) * (w // 2)
    cursor = 0
    found_video = False
    for a, b, kind in sorted(segments, key=lambda seg: seg[0]):
        if a != cursor or b <= a or b > tokens:
            raise ValueError("H3 layout segments must cover the sequence without gaps or overlap")
        if kind == "video":
            if b - a != video_tokens:
                raise ValueError("Video segment does not match H3 latent grid")
            found_video = True
        cursor = b
    if cursor != tokens or not found_video:
        raise ValueError("H3 layout must cover every token and contain video")


def dense_int8_bthd(q, k, v, *, heads):
    """Comfy Kitchen full-connectivity INT8 attention, BHSD -> BTHD.

    Dense refers to the attention connectivity, not unquantized FP32 math.
    The host may instead supply its own native dense backend with this contract.
    """
    import comfy_kitchen as ck

    return ck.int8_attention(q, k, v).transpose(1, 2).contiguous()


def _sparse_attention(q, k, v, *, heads, mode, layout, require_3d):
    from .htrc_flat_fp8_leaf import flat_fp8_leaf_bthd, resolve_live_fp8_leaf_settings

    if require_3d:
        cfg = resolve_live_fp8_leaf_settings(mode)
        if not cfg["tile3d"] or not cfg["fp8_pv"] or cfg["leaf"] != 64:
            raise ValueError("VSA HTRC requires 4x4x4 3D grouping, FP8 PV and LEAF=64")
    return flat_fp8_leaf_bthd(q, k, v, heads=heads, mode=mode, layout=layout)


def attention_bthd(
    q, k, v, *, heads: int, checkpoint_family: str, step_index: int,
    layout=None, mode: str = "balanced", dense_attention=None, mask=None,
):
    """Unmasked H3 self-attention: matching [1,H,S,128] -> [1,S,H,128].

    Supply the same step_index for every block/call in a denoising step,
    including repeated model evaluations. Reset to 0 for each new run.
    For VSA, the native dense backend is used for both initial steps.
    dense_attention, if supplied, must return BTHD and accept heads=H.
    Unsupported shapes and masked attention are rejected; no silent fallback.
    """
    selected = backend_for_step(checkpoint_family, step_index)
    if mask is not None:
        raise ValueError("This H3 entry point supports unmasked self-attention only")
    shape = tuple(q.shape)
    if (
        len(shape) != 4 or tuple(k.shape) != shape or tuple(v.shape) != shape
        or shape[0] != 1 or shape[1] != heads or shape[1] < 1
        or shape[2] < 1 or shape[3] != 128
    ):
        raise ValueError("Expected matching [1,H,S,128] BHSD Q/K/V")
    if selected == "dense":
        dense = dense_int8_bthd if dense_attention is None else dense_attention
        out = dense(q, k, v, heads=heads)
    else:
        require_3d = checkpoint_family == "vsa"
        if require_3d:
            _require_video_layout(layout, shape[2])
        out = _sparse_attention(
            q, k, v, heads=heads, mode=mode, layout=layout, require_3d=require_3d,
        )
    if tuple(out.shape) != (shape[0], shape[2], shape[1], shape[3]):
        raise ValueError("Attention backend must return [1,S,H,128] BTHD")
    return out
