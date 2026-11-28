"""Opt-in HTRC Flat research kernels (v2):
- Zero-copy strided Q reads across MU, Rowmax, and Tile + direct BTHD output write
- Fused 2-pass Triton V-smoothing + per-channel float8e4nv quantization
- BT=64 K8/V_f8 INT8+FP8 Tensor Core stats kernel (8x lower K/V read traffic)
- Low-register Tile kernel (late Q reload in HAS_TAIL), FP8 e4m3 PV with zero in-loop dequant
- Exact trailing-tail fusion (N % leaf != 0, 1..63 tokens) and splits=1 direct epilogue

Does NOT modify or replace default HTRC Flat (h3/htrc_flat_triton.py), DirectFlow
Graph defaults, or ComfyUI production routing. Quality oracle is exact FP32 dense
attention (TF32 disabled) / comfy_kitchen.int8_attention on real H3 captures.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - allows CPU-only import/contract tests
    triton = None
    tl = None


LOG2E = 1.4426950408889634
FP8_E4M3_MAX = 448.0


def _require_triton() -> None:
    if triton is None or tl is None:
        raise RuntimeError("Triton is required for GPU execution of htrc_flat_fp8_leaf")


def _split(n: int, ns: int, bn: int) -> int:
    per = -(-n // ns)
    return max(bn, -(-per // bn) * bn)


def compile_meta(compiled: Any) -> dict[str, int | None]:
    """Extract Triton compiler register/SMEM/spill metadata and SM120 CTA bound."""
    meta = getattr(compiled, "metadata", None)
    n_regs = getattr(compiled, "n_regs", None)
    n_spills = getattr(compiled, "n_spills", None)
    shared = getattr(meta, "shared", None) if meta is not None else None
    warps = getattr(meta, "num_warps", None) if meta is not None else None
    out: dict[str, int | None] = {
        "n_regs": int(n_regs) if n_regs is not None else None,
        "n_spills": int(n_spills) if n_spills is not None else None,
        "shared_B": int(shared) if shared is not None else None,
        "num_warps": int(warps) if warps is not None else None,
    }
    if out["n_regs"] and out["shared_B"] is not None and out["num_warps"]:
        thr = out["num_warps"] * 32
        cta_reg = 65536 // (out["n_regs"] * thr)
        cta_smem = 102400 // max(1, out["shared_B"]) if out["shared_B"] > 0 else 16
        out["sm120_cta_bound"] = int(min(cta_reg, cta_smem, 1536 // thr))
    return out


def validate_config(
    *, leaf: int, group: int, splits: int, exact_keys: int, dim: int
) -> None:
    """Validate structural invariants before GPU dispatch (CPU-testable)."""
    if leaf not in (16, 32, 64):
        raise ValueError(f"leaf must be 16, 32, or 64; got {leaf}")
    if group not in (1, 2, 4):
        raise ValueError(f"group must be 1, 2, or 4; got {group}")
    if splits < 1:
        raise ValueError(f"splits must be >= 1; got {splits}")
    if exact_keys < leaf or exact_keys % leaf != 0:
        raise ValueError(f"exact_keys ({exact_keys}) must be a positive multiple of leaf ({leaf})")
    if dim != 128:
        raise ValueError(f"Only head_dim=128 is supported; got {dim}")


def resolve_live_fp8_leaf_settings(mode: str = "balanced") -> dict[str, Any]:
    """Parse opt-in env knobs for APL_HTRC_FLAT_DISPATCH=fp8_leaf."""
    norm_mode = str(mode).strip().lower()
    default_exact = 4096 if norm_mode == "fast" else 5120
    leaf = int(os.environ.get("APL_HTRC_FP8_LEAF", "64"))
    group = int(os.environ.get("APL_HTRC_FP8_GROUP", "1"))
    exact_keys = int(os.environ.get("APL_HTRC_FP8_EXACT_KEYS", str(default_exact)))
    win_tiles = int(os.environ.get("APL_HTRC_FP8_TILES", "128"))
    head_group = int(os.environ.get("APL_HTRC_FP8_HEAD_GROUP", "4"))
    splits = int(os.environ.get("APL_HTRC_FP8_SPLITS", "1"))
    tile_warps = int(os.environ.get("APL_HTRC_FP8_TILE_WARPS", "4"))
    tile_stages = int(os.environ.get("APL_HTRC_FP8_TILE_STAGES", "2"))
    sel_mode = os.environ.get("APL_HTRC_FP8_SEL_MODE", "mass").strip().lower()
    sel_peak_weight = float(os.environ.get("APL_HTRC_FP8_SEL_PEAK", "4.0"))
    tile3d = os.environ.get("APL_HTRC_FP8_TILE3D", "1").strip().lower() not in {"0", "false", "no", "off"}
    fp8_pv = os.environ.get("APL_HTRC_FP8_PV", "1").strip().lower() not in {"0", "false", "no", "off"}
    per_leaf_ks = os.environ.get(
        "APL_HTRC_FP8_PER_LEAF_KS", "1" if leaf >= 32 else "0"
    ).strip().lower() not in {"0", "false", "no", "off"}
    stats_quant = os.environ.get(
        "APL_HTRC_FP8_STATS_QUANT", "1" if fp8_pv else "0"
    ).strip().lower() not in {"0", "false", "no", "off"}
    validate_config(leaf=leaf, group=group, splits=splits, exact_keys=exact_keys, dim=128)
    if win_tiles < group:
        raise ValueError(f"win_tiles ({win_tiles}) must be >= group ({group})")
    if head_group < 1:
        raise ValueError(f"head_group must be >= 1; got {head_group}")
    if tile_warps not in (4, 8):
        raise ValueError(f"tile_warps must be 4 or 8; got {tile_warps}")
    if tile_stages not in (1, 2, 3):
        raise ValueError(f"tile_stages must be 1, 2, or 3; got {tile_stages}")
    if sel_mode not in ("mass", "rel", "legacy"):
        raise ValueError(f"sel_mode must be 'mass', 'rel', or 'legacy'; got {sel_mode!r}")
    if sel_peak_weight < 0.0:
        raise ValueError(f"sel_peak_weight must be >= 0; got {sel_peak_weight}")
    return {
        "mode": norm_mode,
        "leaf": leaf,
        "group": group,
        "exact_keys": exact_keys,
        "win_tiles": win_tiles,
        "head_group": head_group,
        "splits": splits,
        "tile_warps": tile_warps,
        "tile_stages": tile_stages,
        "sel_mode": sel_mode,
        "sel_peak_weight": sel_peak_weight,
        "tile3d": tile3d,
        "fp8_pv": fp8_pv,
        "per_leaf_ks": per_leaf_ks,
        "stats_quant": stats_quant and fp8_pv,
        "stats_bt": (
            (64 if group >= 2 else 32)
            if (leaf == 64 and stats_quant and fp8_pv)
            else (32 if leaf == 32 else 16)
        ),
        "stats_bl": 2 if (leaf >= 32) else 4,
    }


_PERM_CACHE: dict[tuple, torch.Tensor] = {}


def build_video_cube_perm(
    layout: Any,
    seq_len: int,
    device: torch.device | str,
    cube: tuple[int, int, int] = (4, 4, 4),
) -> torch.Tensor | None:
    """Build exact unpadded 4x4x4 3D-cube token bijection int32[seq_len] for H3 layout.

    Places 4x4x4 video cubes first (aligned with LEAF=64 and T=64 tiles), followed
    by all non-video segments (text, audio, references) in their original order.
    Returns None if layout is absent or does not match seq_len.
    """
    if layout is None:
        return None
    sig = getattr(layout, "signature", None)
    segs = getattr(layout, "segments", None)
    l_seq = getattr(layout, "seq_len", None)
    if sig is None or segs is None or l_seq != int(seq_len) or len(sig) < 4:
        return None
    key = (tuple(sig), tuple(segs), int(seq_len), str(device), tuple(cube))
    cached = _PERM_CACHE.get(key)
    if cached is not None:
        return cached
    latent_t, latent_h, latent_w = int(sig[1]), int(sig[2]), int(sig[3])
    if latent_t <= 0 or latent_h <= 0 or latent_w <= 0 or (latent_h % 2) or (latent_w % 2):
        return None
    grid = (latent_t, latent_h // 2, latent_w // 2)
    video_parts: list[torch.Tensor] = []
    other_parts: list[torch.Tensor] = []
    ct, ch, cw = cube
    for a, b, kind in segs:
        a_i, b_i = int(a), int(b)
        n = b_i - a_i
        if n <= 0:
            continue
        if kind == "video":
            if grid[0] * grid[1] * grid[2] != n:
                return None
            pt = ((grid[0] + ct - 1) // ct) * ct
            ph = ((grid[1] + ch - 1) // ch) * ch
            pw = ((grid[2] + cw - 1) // cw) * cw
            padded = torch.full((pt, ph, pw), -1, dtype=torch.int32, device=device)
            padded[:grid[0], :grid[1], :grid[2]] = torch.arange(a_i, b_i, dtype=torch.int32, device=device).view(*grid)
            cubes = (
                padded.view(pt // ct, ct, ph // ch, ch, pw // cw, cw)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(-1)
            )
            video_parts.append(cubes[cubes >= 0])
        else:
            other_parts.append(torch.arange(a_i, b_i, dtype=torch.int32, device=device))
    if not video_parts:
        return None
    perm = torch.cat(video_parts + other_parts, dim=0).contiguous()
    if int(perm.numel()) != int(seq_len):
        return None
    if len(_PERM_CACHE) >= 8:
        _PERM_CACHE.pop(next(iter(_PERM_CACHE)))
    _PERM_CACHE[key] = perm
    return perm


if triton is not None:

    @triton.jit
    def _quant_k_i8_pertoken_kernel(
        KBF, K8, KS, PERM, H, NKEYS, K_STRIDE_H,
        D: tl.constexpr, BR: tl.constexpr, USE_PERM: tl.constexpr = 0,
    ):
        """Quantize first NKEYS tokens of each head from [H, N_total, D] -> [H, NKEYS, D]."""
        rr = tl.program_id(0) * BR + tl.arange(0, BR)
        dd = tl.arange(0, D)
        active = rr < (H * NKEYS)
        h = rr // NKEYS
        s = rr % NKEYS
        src_s = tl.load(PERM + s, mask=active, other=0) if USE_PERM else s
        k = tl.load(KBF + (h * K_STRIDE_H + src_s)[:, None] * D + dd[None, :],
                    mask=active[:, None], other=0.0).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(k), axis=1) * (1.0 / 127.0), 1.0e-20)
        x = tl.div_rn(k, scale[:, None])
        nearest = tl.inline_asm_elementwise(
            asm="cvt.rni.s32.f32 $0, $1;",
            constraints="=r,f",
            args=[x], dtype=tl.int32, is_pure=True, pack=1,
        )
        quant = tl.minimum(tl.maximum(nearest, -127), 127).to(tl.int8)
        tl.store(K8 + rr[:, None] * D + dd[None, :], quant, mask=active[:, None])
        tl.store(KS + rr, scale, mask=active)

    @triton.jit
    def _quant_k_i8_perleaf_kernel(
        KBF, K8, KS_LEAF, PERM, H, NB, K_STRIDE_H,
        LEAF: tl.constexpr, D: tl.constexpr, USE_PERM: tl.constexpr = 0,
    ):
        """Quantize each contiguous [LEAF, D] key block (optionally via PERM) with one FP32 scale."""
        pid = tl.program_id(0)
        h = pid // NB
        l = pid % NB
        s = tl.arange(0, LEAF)
        d = tl.arange(0, D)
        tok = l * LEAF + s
        src_tok = tl.load(PERM + tok) if USE_PERM else tok
        dst_base = (h * NB + l) * LEAF
        k = tl.load(KBF + (h * K_STRIDE_H + src_tok)[:, None] * D + d[None, :]).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(k)) * (1.0 / 127.0), 1.0e-20)
        x = tl.div_rn(k, sc)
        nearest = tl.inline_asm_elementwise(
            asm="cvt.rni.s32.f32 $0, $1;",
            constraints="=r,f",
            args=[x], dtype=tl.int32, is_pure=True, pack=1,
        )
        quant = tl.minimum(tl.maximum(nearest, -127), 127).to(tl.int8)
        tl.store(K8 + (dst_base + s)[:, None] * D + d[None, :], quant)
        tl.store(KS_LEAF + h * NB + l, sc)

    @triton.jit
    def _v_stats_chunk_kernel(V, PSUM, PMAX, PMIN, N, NCHUNKS,
                              CHUNK: tl.constexpr, D: tl.constexpr):
        """Pass 1a: single read of V [H, N, D] for per-chunk sum, max, and min.

        Uses exact identity: max_t |v_t - mean| = max(max_t v_t - mean, mean - min_t v_t).
        """
        h = tl.program_id(0)
        c = tl.program_id(1)
        r = c * CHUNK + tl.arange(0, CHUNK)
        d = tl.arange(0, D)
        m = r < N
        base_v = h * N
        x = tl.load(V + (base_v + r)[:, None] * D + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        psum = tl.sum(x, axis=0)
        pmax = tl.max(tl.where(m[:, None], x, -1.0e30), axis=0)
        pmin = tl.min(tl.where(m[:, None], x, 1.0e30), axis=0)
        out_off = (h * NCHUNKS + c) * D + d
        tl.store(PSUM + out_off, psum)
        tl.store(PMAX + out_off, pmax)
        tl.store(PMIN + out_off, pmin)

    @triton.jit
    def _v_reduce_stats_kernel(PSUM, PMAX, PMIN, VMEAN, SV, N, NCHUNKS,
                               BLOCK_C: tl.constexpr, D: tl.constexpr):
        """Pass 1b: reduce chunk statistics into VMEAN [H, D] and per-channel SV [H, D]."""
        h = tl.program_id(0)
        d = tl.arange(0, D)
        acc_sum = tl.zeros((D,), dtype=tl.float32)
        acc_max = tl.full((D,), -1.0e30, dtype=tl.float32)
        acc_min = tl.full((D,), 1.0e30, dtype=tl.float32)
        for c0 in range(0, NCHUNKS, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            cm = c < NCHUNKS
            off = (h * NCHUNKS + c)[:, None] * D + d[None, :]
            acc_sum += tl.sum(tl.load(PSUM + off, mask=cm[:, None], other=0.0), axis=0)
            acc_max = tl.maximum(acc_max, tl.max(tl.load(PMAX + off, mask=cm[:, None], other=-1.0e30), axis=0))
            acc_min = tl.minimum(acc_min, tl.min(tl.load(PMIN + off, mask=cm[:, None], other=1.0e30), axis=0))
        vmean = acc_sum / N
        amax = tl.maximum(acc_max - vmean, vmean - acc_min)
        sv = tl.maximum(amax * (1.0 / 448.0), 1.0e-20)
        tl.store(VMEAN + h * D + d, vmean)
        tl.store(SV + h * D + d, sv)

    @triton.jit
    def _v_quant_fp8_kernel(
        V, VMEAN, SV, VF8, PERM, N,
        BR: tl.constexpr, D: tl.constexpr, USE_PERM: tl.constexpr = 0,
    ):
        """Pass 2: quantize centered V [H, N, D] -> float8e4nv (optionally into PERM order)."""
        h = tl.program_id(0)
        b = tl.program_id(1)
        r = b * BR + tl.arange(0, BR)
        d = tl.arange(0, D)
        m = r < N
        src_r = tl.load(PERM + r, mask=m, other=0) if USE_PERM else r
        vmean = tl.load(VMEAN + h * D + d)
        inv_sv = 1.0 / tl.load(SV + h * D + d)
        src_off = (h * N + src_r)[:, None] * D + d[None, :]
        dst_off = (h * N + r)[:, None] * D + d[None, :]
        x = tl.load(V + src_off, mask=m[:, None], other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum((x - vmean[None, :]) * inv_sv[None, :], -448.0), 448.0)
        tl.store(VF8 + dst_off, q.to(tl.float8e4nv), mask=m[:, None])

    @triton.jit
    def _mu_window_kernel(
        Q, MU, PERM, row_start, n_orig, cur_c,
        GROUP_ROWS: tl.constexpr, D: tl.constexpr, USE_PERM: tl.constexpr = 0,
    ):
        """Zero-copy exact query-center mean directly from [H, n_orig, D] Q (optionally via PERM)."""
        h = tl.program_id(0)
        c = tl.program_id(1)
        base_r = row_start + c * GROUP_ROWS
        r = base_r + tl.arange(0, GROUP_ROWS)
        d = tl.arange(0, D)
        m = r < n_orig
        src_r = tl.load(PERM + r, mask=m, other=0) if USE_PERM else r
        x = tl.load(Q + (h * n_orig + src_r)[:, None] * D + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        cnt = tl.maximum(tl.minimum(n_orig - base_r, GROUP_ROWS), 1)
        tl.store(MU + (h * cur_c + c) * D + d, tl.sum(x, axis=0) / cnt)

    @triton.jit
    def _stats_i8_fp8_log2_kernel(
        MU, K8, KS, VF8, G, LZ, VB, SG, nb, scale,
        D: tl.constexpr, BT: tl.constexpr, LEAF: tl.constexpr, BL: tl.constexpr,
        BATCH_TILES_PER_HEAD: tl.constexpr,
        BATCH_K8_ROWS: tl.constexpr,
        BATCH_V_ROWS: tl.constexpr,
        BATCH_TILE_BLOCKS_PER_HEAD: tl.constexpr,
        PER_LEAF_KS: tl.constexpr = 1,
    ):
        """Fast quantized leaf cumulants over pre-quantized K8 (int8) and VF8 (float8e4nv).

        Because VF8 is already centered by v_mean and scaled by 1/sv, any convex
        combination w @ VF8 automatically lies in [-448, 448] and directly produces
        VB_f8 in the exact same coordinate frame without loading BF16 V, sv, or v_mean.
        """
        pt = tl.program_id(0)
        pl = tl.program_id(1)
        head = pt // BATCH_TILE_BLOCKS_PER_HEAD
        local_t = (pt % BATCH_TILE_BLOCKS_PER_HEAD) * BT + tl.arange(0, BT)
        t = head * BATCH_TILES_PER_HEAD + local_t
        tm = local_t < BATCH_TILES_PER_HEAD
        k8_base = head * BATCH_K8_ROWS
        v_base = head * BATCH_V_ROWS
        d = tl.arange(0, D)
        s = tl.arange(0, LEAF)

        mu = tl.load(MU + t[:, None] * D + d[None, :], mask=tm[:, None], other=0.0)
        smu = tl.maximum(tl.max(tl.abs(mu), axis=1) * (1.0 / 127.0), 1.0e-20)
        xmu = mu / smu[:, None]
        mu8 = tl.minimum(tl.maximum(tl.where(xmu >= 0, xmu + 0.5, xmu - 0.5), -127.0), 127.0).to(tl.int8)
        smu_scale_log2 = smu * (scale * 1.4426950408889634)

        for j in tl.static_range(0, BL):
            l = pl * BL + j
            if l < nb:
                k8 = tl.load(K8 + (k8_base + l * LEAF + s)[:, None] * D + d[None, :])
                if PER_LEAF_KS:
                    ksc = tl.load(KS + head * nb + l)
                    a = tl.dot(mu8, tl.trans(k8)).to(tl.float32) * (smu_scale_log2 * ksc)[:, None]
                else:
                    ksc = tl.load(KS + k8_base + l * LEAF + s)
                    a = tl.dot(mu8, tl.trans(k8)).to(tl.float32) * (smu_scale_log2[:, None] * ksc[None, :])

                m = tl.max(a, axis=1)
                w = tl.math.exp2(a - m[:, None])
                z = tl.sum(w, axis=1)
                w = w / z[:, None]

                if PER_LEAF_KS:
                    sw = tl.maximum(tl.max(w, axis=1) * (1.0 / 127.0), 1.0e-30)
                    w_i8 = tl.minimum(w / sw[:, None] + 0.5, 127.0).to(tl.int8)
                    g = tl.dot(w_i8, k8).to(tl.float32) * (sw * (ksc * scale))[:, None]
                else:
                    wk = w * ksc[None, :]
                    sw = tl.maximum(tl.max(wk, axis=1) * (1.0 / 127.0), 1.0e-30)
                    w_i8 = tl.minimum(wk / sw[:, None] + 0.5, 127.0).to(tl.int8)
                    g = tl.dot(w_i8, k8).to(tl.float32) * (sw * scale)[:, None]

                off = (t * nb + l)[:, None] * D + d[None, :]
                am = tl.maximum(tl.max(tl.abs(g), axis=1), 1.0e-30)
                sg = am * (1.0 / 127.0)
                xg = g * (127.0 / am)[:, None]
                xg = tl.minimum(tl.maximum(tl.where(xg >= 0, xg + 0.5, xg - 0.5), -127.0), 127.0)
                tl.store(G + off, xg.to(tl.int8), mask=tm[:, None])
                tl.store(SG + t * nb + l, sg, mask=tm)
                tl.store(LZ + t * nb + l, m + tl.math.log2(z), mask=tm)

                vf8 = tl.load(VF8 + (v_base + l * LEAF + s)[:, None] * D + d[None, :])
                w_f8 = (w * 448.0).to(tl.float8e4nv)
                vb = tl.dot(w_f8, vf8) * (1.0 / 448.0)
                tl.store(VB + off, tl.minimum(tl.maximum(vb, -448.0), 448.0).to(tl.float8e4nv), mask=tm[:, None])

    @triton.jit
    def _stats_bf16_log2_kernel(
        MU, K, V, G, LZ, VB, SG, nb, scale,
        D: tl.constexpr, BT: tl.constexpr, LEAF: tl.constexpr, BL: tl.constexpr,
        BATCH_TILES_PER_HEAD: tl.constexpr,
        BATCH_KEY_ROWS: tl.constexpr,
        BATCH_TILE_BLOCKS_PER_HEAD: tl.constexpr,
        FP8_VB: tl.constexpr = 0, SV=None, VMEAN=None,
    ):
        """Reference BF16 Tensor Core leaf cumulants (fallback / ablation oracle)."""
        pt = tl.program_id(0)
        pl = tl.program_id(1)
        head = pt // BATCH_TILE_BLOCKS_PER_HEAD
        local_t = (pt % BATCH_TILE_BLOCKS_PER_HEAD) * BT + tl.arange(0, BT)
        t = head * BATCH_TILES_PER_HEAD + local_t
        tm = local_t < BATCH_TILES_PER_HEAD
        key_base = head * BATCH_KEY_ROWS
        d = tl.arange(0, D)
        s = tl.arange(0, LEAF)
        mu_bf = tl.load(MU + t[:, None] * D + d[None, :], mask=tm[:, None], other=0.0).to(tl.bfloat16)
        scale_log2 = scale * 1.4426950408889634
        if FP8_VB:
            inv_sv = 1.0 / tl.load(SV + head * D + d)
            vmean = tl.load(VMEAN + head * D + d)
        for j in tl.static_range(0, BL):
            l = pl * BL + j
            if l < nb:
                kj = tl.load(K + (key_base + l * LEAF + s)[:, None] * D + d[None, :])
                vj = tl.load(V + (key_base + l * LEAF + s)[:, None] * D + d[None, :])
                a = tl.dot(mu_bf, tl.trans(kj)) * scale_log2
                m = tl.max(a, axis=1)
                w = tl.math.exp2(a - m[:, None])
                z = tl.sum(w, axis=1)
                w_bf = (w / z[:, None]).to(tl.bfloat16)
                g = tl.dot(w_bf, kj) * scale
                vb = tl.dot(w_bf, vj)
                off = (t * nb + l)[:, None] * D + d[None, :]
                am = tl.maximum(tl.max(tl.abs(g), axis=1), 1.0e-30)
                sg = am * (1.0 / 127.0)
                x = g * (127.0 / am)[:, None]
                x = tl.where(x >= 0, x + 0.5, x - 0.5)
                tl.store(G + off, x.to(tl.int8), mask=tm[:, None])
                if FP8_VB:
                    vb_q = tl.minimum(tl.maximum((vb - vmean[None, :]) * inv_sv[None, :], -448.0), 448.0)
                    tl.store(VB + off, vb_q.to(tl.float8e4nv), mask=tm[:, None])
                else:
                    tl.store(VB + off, vb.to(tl.bfloat16), mask=tm[:, None])
                tl.store(SG + t * nb + l, sg, mask=tm)
                tl.store(LZ + t * nb + l, m + tl.math.log2(z), mask=tm)

    @triton.jit
    def _rowmax_log2_direct_kernel(
        Q, MU, G, LZ, SEL, SG, PERM, row_start, n_orig, nb, lps,
        BATCH_CENTERS_PER_HEAD: tl.constexpr,
        T: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
        USE_PERM: tl.constexpr = 0,
    ):
        """Zero-copy base-2 aligned rowmax selector reading directly from [H, n_orig, D] Q."""
        t = tl.program_id(0)
        sp = tl.program_id(1)
        head = t // BATCH_CENTERS_PER_HEAD
        local_c = t % BATCH_CENTERS_PER_HEAD
        row = row_start + local_c * T + tl.arange(0, T)
        rm = row < n_orig
        src_row = tl.load(PERM + row, mask=rm, other=0) if USE_PERM else row
        d = tl.arange(0, D)

        q = tl.load(Q + (head * n_orig + src_row)[:, None] * D + d[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        mu = tl.load(MU + t * D + d)
        dq = tl.where(rm[:, None], q - mu[None, :], 0.0)
        sdq = tl.maximum(tl.max(tl.abs(dq), axis=1) * (1.0 / 127.0), 1.0e-20)
        x = dq / sdq[:, None]
        dq8 = tl.minimum(tl.maximum(tl.where(x >= 0, x + 0.5, x - 0.5), -127.0), 127.0).to(tl.int8)
        sdq_log2 = sdq * 1.4426950408889634

        lo = sp * lps
        hi = tl.minimum(nb, lo + lps)
        for n0 in range(lo, hi, BN):
            c = n0 + tl.arange(0, BN)
            cm = c < hi
            lz = tl.load(LZ + t * nb + c, mask=cm, other=float("-inf"))
            g = tl.load(G + (t * nb + c)[:, None] * D + d[None, :], mask=cm[:, None], other=0.0)
            sgc = tl.load(SG + t * nb + c, mask=cm, other=0.0)
            sc = tl.dot(dq8, tl.trans(g)).to(tl.float32) * (sdq_log2[:, None] * sgc[None, :])
            sc = tl.where(rm[:, None], sc, float("-inf"))
            tl.store(SEL + t * nb + c, tl.max(sc, axis=0) + lz, mask=cm)

    @triton.jit
    def _sel_norm_log2_kernel(
        Q, MU, G, LZ, SEL, SG, PERM, row_start, n_orig, nb, peak_weight,
        BATCH_CENTERS_PER_HEAD: tl.constexpr,
        T: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
        USE_MASS: tl.constexpr = 1, USE_PERM: tl.constexpr = 0,
    ):
        """Per-row normalized leaf importance kernel (eliminates single-row logit dominance).

        USE_MASS=1: SEL[t, l] = sum_r p[r, l] + peak_weight * max_r p[r, l],
                    where p[r, l] = softmax_l(dq[r] @ G[l] + LZ[l]).
        USE_MASS=0: SEL[t, l] = max_r (dq[r] @ G[l] + LZ[l] - row_max[r]) <= 0.
        """
        t = tl.program_id(0)
        head = t // BATCH_CENTERS_PER_HEAD
        local_c = t % BATCH_CENTERS_PER_HEAD
        row = row_start + local_c * T + tl.arange(0, T)
        rm = row < n_orig
        src_row = tl.load(PERM + row, mask=rm, other=0) if USE_PERM else row
        d = tl.arange(0, D)

        q = tl.load(Q + (head * n_orig + src_row)[:, None] * D + d[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        mu = tl.load(MU + t * D + d)
        dq = tl.where(rm[:, None], q - mu[None, :], 0.0)
        sdq = tl.maximum(tl.max(tl.abs(dq), axis=1) * (1.0 / 127.0), 1.0e-20)
        x = dq / sdq[:, None]
        dq8 = tl.minimum(tl.maximum(tl.where(x >= 0, x + 0.5, x - 0.5), -127.0), 127.0).to(tl.int8)
        sdq_log2 = sdq * 1.4426950408889634

        row_max = tl.full((T,), float("-inf"), tl.float32)
        row_sum = tl.zeros((T,), tl.float32)
        for n0 in range(0, nb, BN):
            c = n0 + tl.arange(0, BN)
            cm = c < nb
            lz = tl.load(LZ + t * nb + c, mask=cm, other=float("-inf"))
            g = tl.load(G + (t * nb + c)[:, None] * D + d[None, :], mask=cm[:, None], other=0.0)
            sgc = tl.load(SG + t * nb + c, mask=cm, other=0.0)
            sc = tl.dot(dq8, tl.trans(g)).to(tl.float32) * (sdq_log2[:, None] * sgc[None, :]) + lz[None, :]
            sc = tl.where(cm[None, :], sc, float("-inf"))
            m_new = tl.maximum(row_max, tl.max(sc, axis=1))
            if USE_MASS:
                m_s = tl.where(m_new == float("-inf"), 0.0, m_new)
                row_sum = row_sum * tl.math.exp2(row_max - m_s) + tl.sum(tl.math.exp2(sc - m_s[:, None]), axis=1)
            row_max = m_new

        if USE_MASS:
            norm = tl.where(row_max == float("-inf"), 0.0, row_max + tl.math.log2(tl.maximum(row_sum, 1.0e-30)))
        else:
            norm = tl.where(row_max == float("-inf"), 0.0, row_max)

        for n0 in range(0, nb, BN):
            c = n0 + tl.arange(0, BN)
            cm = c < nb
            lz = tl.load(LZ + t * nb + c, mask=cm, other=float("-inf"))
            g = tl.load(G + (t * nb + c)[:, None] * D + d[None, :], mask=cm[:, None], other=0.0)
            sgc = tl.load(SG + t * nb + c, mask=cm, other=0.0)
            sc = tl.dot(dq8, tl.trans(g)).to(tl.float32) * (sdq_log2[:, None] * sgc[None, :]) + lz[None, :] - norm[:, None]
            if USE_MASS:
                p = tl.where(rm[:, None], tl.math.exp2(sc), 0.0)
                score = tl.sum(p, axis=0) + peak_weight * tl.max(p, axis=0)
                tl.store(SEL + t * nb + c, score, mask=cm)
            else:
                sc = tl.where(rm[:, None], sc, float("-inf"))
                tl.store(SEL + t * nb + c, tl.max(sc, axis=0), mask=cm)

    @triton.jit
    def _tile_fp8_leaf_kernel(
        Q, MU, G, LZ, VB, EXCL, IDX, K8, V, KBF, PM, PL, PACC, OUT, SG, KS, PERM,
        row_start, n_orig, nb, kx, lps, eps, nkeys, ntail, scale,
        out_stride_row, out_head_offset,
        T: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BN_NEAR: tl.constexpr,
        LEAF: tl.constexpr, GR: tl.constexpr,
        BATCH_TILES_PER_HEAD: tl.constexpr,
        BATCH_K8_ROWS: tl.constexpr,
        BATCH_V_ROWS: tl.constexpr,
        PER_LEAF_KS: tl.constexpr = 1,
        FP8_PV: tl.constexpr = 1,
        DIRECT_OUT: tl.constexpr = 1,
        OUT_BTHD: tl.constexpr = 0,
        HAS_TAIL: tl.constexpr = 0,
        DEFER_Q8: tl.constexpr = 1,
        USE_PERM: tl.constexpr = 0,
        SV=None, VMEAN=None,
    ):
        """v2/v3 HTRC Flat Tile kernel with optional fused 3D-cube token permutation:
        - Zero-copy strided Q read directly from [H, n_orig, D] (via PERM when USE_PERM=1)
        - Direct strided scatter-write into [n_orig, H_total, D] BTHD (zero inverse-perm pass!)
        - Disjoint dq8 / q8 live ranges (DEFER_Q8) + deferred V load (keeps SMEM < 50 KB
          so SM120 runs 2 CTAs/SM even with HAS_TAIL=1)
        - Zero-in-loop-dequant FP8 e4m3 PV and contiguous LEAF==BN_NEAR scalar IDX blocks
        """
        t = tl.program_id(0)
        head = t // BATCH_TILES_PER_HEAD
        local_t = t % BATCH_TILES_PER_HEAD
        k8_base = head * BATCH_K8_ROWS
        v_base = head * BATCH_V_ROWS
        gt = t // GR
        sp = tl.program_id(1)
        ns = tl.num_programs(1)
        r = tl.arange(0, T)
        row = row_start + local_t * T + r
        rm = row < n_orig
        src_row = tl.load(PERM + row, mask=rm, other=0) if USE_PERM else row
        d = tl.arange(0, D)

        # Quantize dq8 for far loop; optionally defer q8 until after far loop so
        # dq8 and q8 never overlap in SMEM/registers (halves SMEM pressure on SM120).
        q_in = tl.load(Q + (head * n_orig + src_row)[:, None] * D + d[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        mu = tl.load(MU + gt * D + d)
        dq = q_in - mu[None, :]

        sdq = tl.maximum(tl.max(tl.abs(dq), axis=1) * (1.0 / 127.0), 1.0e-20)
        xdq = dq / sdq[:, None]
        dq8 = tl.minimum(tl.maximum(tl.where(xdq >= 0, xdq + 0.5, xdq - 0.5), -127.0), 127.0).to(tl.int8)
        sdq_log2 = sdq * 1.4426950408889634

        if not DEFER_Q8:
            sq = tl.maximum(tl.max(tl.abs(q_in), axis=1) * (1.0 / 127.0), 1.0e-20)
            xq = q_in / sq[:, None]
            q8 = tl.minimum(tl.maximum(tl.where(xq >= 0, xq + 0.5, xq - 0.5), -127.0), 127.0).to(tl.int8)
            sq_scale_log2 = sq * (scale * 1.4426950408889634)

        m_i = tl.full((T,), float("-inf"), tl.float32)
        l_i = tl.zeros((T,), tl.float32)
        acc = tl.zeros((T, D), tl.float32)

        lo = sp * lps
        hi = tl.minimum(nb, lo + lps)
        for n0 in range(lo, hi, BN):
            c = n0 + tl.arange(0, BN)
            cm = c < hi
            lz = tl.load(LZ + gt * nb + c, mask=cm, other=float("-inf"))
            ex = tl.load(EXCL + gt * nb + c, mask=cm, other=1)
            g = tl.load(G + (gt * nb + c)[:, None] * D + d[None, :], mask=cm[:, None], other=0.0)
            sgc = tl.load(SG + gt * nb + c, mask=cm, other=0.0)
            sc = tl.dot(dq8, tl.trans(g)).to(tl.float32) * (sdq_log2[:, None] * sgc[None, :]) + lz[None, :]
            sc = tl.where(((ex == 0) & cm)[None, :], sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            m_s = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(sc - m_s[:, None])
            alpha = tl.math.exp2(m_i - m_s)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            vb = tl.load(VB + (gt * nb + c)[:, None] * D + d[None, :], mask=cm[:, None], other=0.0)
            if FP8_PV:
                p_f8 = (p * 448.0).to(tl.float8e4nv)
                acc = tl.dot(p_f8, vb, acc=acc * alpha[:, None])
            else:
                acc = tl.dot(p.to(tl.bfloat16), vb, acc=acc * alpha[:, None])
            m_i = m_new

        if DEFER_Q8:
            q_in2 = tl.load(Q + (head * n_orig + src_row)[:, None] * D + d[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
            sq = tl.maximum(tl.max(tl.abs(q_in2), axis=1) * (1.0 / 127.0), 1.0e-20)
            xq = q_in2 / sq[:, None]
            q8 = tl.minimum(tl.maximum(tl.where(xq >= 0, xq + 0.5, xq - 0.5), -127.0), 127.0).to(tl.int8)
            sq_scale_log2 = sq * (scale * 1.4426950408889634)

        if LEAF == BN_NEAR:
            l_lo = sp * (eps // LEAF)
            l_hi = tl.minimum(kx, l_lo + (eps // LEAF))
            s_off = tl.arange(0, LEAF)
            for li in range(l_lo, l_hi):
                leaf = tl.load(IDX + gt * kx + li)
                tok = leaf * LEAF + s_off
                kk = tl.load(K8 + (k8_base + tok)[:, None] * D + d[None, :])
                if PER_LEAF_KS:
                    ksc = tl.load(KS + head * nb + leaf)
                    sc = tl.dot(q8, tl.trans(kk)).to(tl.float32) * (sq_scale_log2 * ksc)[:, None]
                else:
                    ksc = tl.load(KS + k8_base + tok)
                    sc = tl.dot(q8, tl.trans(kk)).to(tl.float32) * (sq_scale_log2[:, None] * ksc[None, :])
                m_new = tl.maximum(m_i, tl.max(sc, axis=1))
                m_s = tl.where(m_new == float("-inf"), 0.0, m_new)
                p = tl.math.exp2(sc - m_s[:, None])
                alpha = tl.math.exp2(m_i - m_s)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                vv = tl.load(V + (v_base + tok)[:, None] * D + d[None, :])
                if FP8_PV:
                    p_f8 = (p * 448.0).to(tl.float8e4nv)
                    acc = tl.dot(p_f8, vv, acc=acc * alpha[:, None])
                else:
                    acc = tl.dot(p.to(tl.bfloat16), vv, acc=acc * alpha[:, None])
                m_i = m_new
        else:
            e_n = kx * LEAF
            e_lo = sp * eps
            e_hi = tl.minimum(e_n, e_lo + eps)
            for e0 in range(e_lo, e_hi, BN_NEAR):
                j = e0 + tl.arange(0, BN_NEAR)
                jm = j < e_hi
                leaf = tl.load(IDX + gt * kx + j // LEAF, mask=jm, other=0)
                tok = leaf * LEAF + j % LEAF
                kk = tl.load(K8 + (k8_base + tok)[:, None] * D + d[None, :], mask=jm[:, None], other=0.0)
                if PER_LEAF_KS:
                    ksc = tl.load(KS + head * nb + leaf, mask=jm, other=0.0)
                else:
                    ksc = tl.load(KS + k8_base + tok, mask=jm, other=0.0)
                sc = tl.dot(q8, tl.trans(kk)).to(tl.float32) * (sq_scale_log2[:, None] * ksc[None, :])
                sc = tl.where(jm[None, :], sc, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(sc, axis=1))
                m_s = tl.where(m_new == float("-inf"), 0.0, m_new)
                p = tl.math.exp2(sc - m_s[:, None])
                alpha = tl.math.exp2(m_i - m_s)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                vv = tl.load(V + (v_base + tok)[:, None] * D + d[None, :], mask=jm[:, None], other=0.0)
                if FP8_PV:
                    p_f8 = (p * 448.0).to(tl.float8e4nv)
                    acc = tl.dot(p_f8, vv, acc=acc * alpha[:, None])
                else:
                    acc = tl.dot(p.to(tl.bfloat16), vv, acc=acc * alpha[:, None])
                m_i = m_new

        if HAS_TAIL:
            # Reload BF16 Q once at the very end so FP32 Q is never live during far/near loops.
            jt = tl.arange(0, 64)
            jtm = (jt < ntail) & (sp == ns - 1)
            tok_t = nkeys + jt
            src_tok_t = tl.load(PERM + tok_t, mask=jtm, other=0) if USE_PERM else tok_t
            q_bf = tl.load(Q + (head * n_orig + src_row)[:, None] * D + d[None, :], mask=rm[:, None], other=0.0)
            tk_bf = tl.load(KBF + (v_base + src_tok_t)[:, None] * D + d[None, :], mask=jtm[:, None], other=0.0)
            sc_t = tl.dot(q_bf, tl.trans(tk_bf)) * (scale * 1.4426950408889634)
            sc_t = tl.where(jtm[None, :], sc_t, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc_t, axis=1))
            m_s = tl.where(m_new == float("-inf"), 0.0, m_new)
            p_t = tl.math.exp2(sc_t - m_s[:, None])
            alpha_t = tl.math.exp2(m_i - m_s)
            l_i = l_i * alpha_t + tl.sum(p_t, axis=1)
            tv = tl.load(V + (v_base + tok_t)[:, None] * D + d[None, :], mask=jtm[:, None], other=0.0)
            if FP8_PV:
                p_t_f8 = (p_t * 448.0).to(tl.float8e4nv)
                acc = tl.dot(p_t_f8, tv, acc=acc * alpha_t[:, None])
            else:
                acc = tl.dot(p_t.to(tl.bfloat16), tv, acc=acc * alpha_t[:, None])
            m_i = m_new

        if DIRECT_OUT:
            out = acc / tl.maximum(l_i, 1.0e-30)[:, None]
            if FP8_PV:
                sv = tl.load(SV + head * D + d)
                vm = tl.load(VMEAN + head * D + d)
                out = out * (sv[None, :] * (1.0 / 448.0)) + vm[None, :]
            if OUT_BTHD:
                tl.store(
                    OUT + src_row[:, None] * out_stride_row + (out_head_offset + head) * D + d[None, :],
                    out.to(OUT.dtype.element_ty),
                    mask=rm[:, None],
                )
            else:
                tl.store(
                    OUT + (head * n_orig + src_row)[:, None] * D + d[None, :],
                    out.to(OUT.dtype.element_ty),
                    mask=rm[:, None],
                )
        else:
            base = t * ns + sp
            tl.store(PM + base * T + r, m_i)
            tl.store(PL + base * T + r, l_i)
            tl.store(PACC + (base * T + r)[:, None] * D + d[None, :], acc)

    @triton.jit
    def _merge_exp2_fp8_kernel(
        PM, PL, PACC, OUT, PERM, row_start, n_orig, out_stride_row, out_head_offset,
        NS: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
        FP8_PV: tl.constexpr = 1, OUT_BTHD: tl.constexpr = 0,
        USE_PERM: tl.constexpr = 0,
        SV=None, VMEAN=None, BATCH_TILES_PER_HEAD: tl.constexpr = 1,
    ):
        t = tl.program_id(0)
        head = t // BATCH_TILES_PER_HEAD
        local_t = t % BATCH_TILES_PER_HEAD
        r = tl.arange(0, T)
        row = row_start + local_t * T + r
        rm = row < n_orig
        src_row = tl.load(PERM + row, mask=rm, other=0) if USE_PERM else row
        d = tl.arange(0, D)
        mm = tl.full((T,), float("-inf"), tl.float32)
        for si in tl.static_range(0, NS):
            mm = tl.maximum(mm, tl.load(PM + (t * NS + si) * T + r))
        mm = tl.where(mm == float("-inf"), 0.0, mm)
        den = tl.zeros((T,), tl.float32)
        num = tl.zeros((T, D), tl.float32)
        for si in tl.static_range(0, NS):
            w = tl.math.exp2(tl.load(PM + (t * NS + si) * T + r) - mm)
            den += tl.load(PL + (t * NS + si) * T + r) * w
            num += tl.load(PACC + ((t * NS + si) * T + r)[:, None] * D + d[None, :]) * w[:, None]
        out = num / tl.maximum(den, 1.0e-30)[:, None]
        if FP8_PV:
            sv = tl.load(SV + head * D + d)
            vm = tl.load(VMEAN + head * D + d)
            out = out * (sv[None, :] * (1.0 / 448.0)) + vm[None, :]
        if OUT_BTHD:
            tl.store(
                OUT + src_row[:, None] * out_stride_row + (out_head_offset + head) * D + d[None, :],
                out.to(OUT.dtype.element_ty),
                mask=rm[:, None],
            )
        else:
            tl.store(
                OUT + (head * n_orig + src_row)[:, None] * D + d[None, :],
                out.to(OUT.dtype.element_ty),
                mask=rm[:, None],
            )


def quantize_v_fp8_smoothed(
    v_hnd: torch.Tensor,
    *,
    chunk: int = 256,
    buffers: dict[str, torch.Tensor] | None = None,
    token_perm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 2-pass Triton V-smoothing + per-channel float8_e4m3fn quantization.

    Quantizes ALL N tokens (optionally gathering into token_perm order in Pass 2)
    so main and tail tokens share identical per-channel scale and mean.
    Returns (v_fp8 [H, N, D], sv [H, D] fp32, vmean [H, D] fp32).
    """
    _require_triton()
    if v_hnd.ndim != 3 or not v_hnd.is_cuda or v_hnd.shape[-1] != 128:
        raise ValueError("Expected CUDA [H, N, 128] V tensor")
    v_c = v_hnd.contiguous()
    h, n, d = v_c.shape
    nchunks = triton.cdiv(n, chunk)
    dev = v_c.device

    def _get(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if buffers is None:
            return torch.empty(shape, device=dev, dtype=dtype)
        b = buffers.get(name)
        if b is None or tuple(b.shape) != shape or b.dtype != dtype or b.device != dev:
            b = torch.empty(shape, device=dev, dtype=dtype)
            buffers[name] = b
        return b

    psum = _get("v_psum", (h, nchunks, d), torch.float32)
    pmax = _get("v_pmax", (h, nchunks, d), torch.float32)
    pmin = _get("v_pmin", (h, nchunks, d), torch.float32)
    vmean = _get("v_mean", (h, d), torch.float32)
    sv = _get("v_sv", (h, d), torch.float32)
    vf8 = _get("v_f8", (h, n, d), torch.float8_e4m3fn)

    _v_stats_chunk_kernel[(h, nchunks)](
        v_c, psum, pmax, pmin, n, nchunks, CHUNK=chunk, D=d, num_warps=4
    )
    _v_reduce_stats_kernel[(h,)](
        psum, pmax, pmin, vmean, sv, n, nchunks, BLOCK_C=64, D=d, num_warps=4
    )
    use_perm = int(token_perm is not None)
    perm_arg = token_perm if token_perm is not None else vmean
    _v_quant_fp8_kernel[(h, triton.cdiv(n, 64))](
        v_c, vmean, sv, vf8, perm_arg, n, BR=64, D=d, USE_PERM=use_perm, num_warps=4
    )
    return vf8, sv, vmean


@torch.inference_mode()
def flat_fp8_leaf_attention(
    q_hnd: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
    *,
    leaf: int = 64,
    exact_keys: int = 5120,
    group: int = 1,
    splits: int = 1,
    win_tiles: int = 128,
    fp8_pv: bool = True,
    per_leaf_ks: bool = True,
    stats_quant: bool = True,
    stats_bt: int | None = None,
    stats_bl: int | None = None,
    sel_mode: str = "mass",
    sel_peak_weight: float = 4.0,
    stages: int = 2,
    warps: int = 4,
    ws: dict[str, torch.Tensor] | None = None,
    meta_out: dict[str, Any] | None = None,
    out_bthd: torch.Tensor | None = None,
    out_head_offset: int = 0,
    token_perm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Opt-in multi-head HTRC Flat attention over [H, N, 128] BF16 CUDA tensors.

    Zero-copy Q read, zero per-window allocations, optional direct write into
    caller-owned [N, H_total, 128] BTHD output tensor.
    """
    _require_triton()
    if q_hnd.ndim != 3 or k_hnd.shape != q_hnd.shape or v_hnd.shape != q_hnd.shape:
        raise ValueError("Expected matching CUDA [H, N, 128] Q, K, V tensors")
    if not (q_hnd.is_cuda and k_hnd.is_cuda and v_hnd.is_cuda):
        raise ValueError("Q, K, V must be CUDA tensors")
    h, n_orig, d = map(int, q_hnd.shape)
    validate_config(leaf=leaf, group=group, splits=splits, exact_keys=exact_keys, dim=d)
    if n_orig < leaf:
        raise ValueError(f"Sequence length N={n_orig} must be >= leaf={leaf}")

    use_stats_quant = bool(stats_quant and fp8_pv)
    if stats_bt is None:
        stats_bt = (
            (64 if group >= 2 else 32)
            if (leaf == 64 and use_stats_quant)
            else (32 if leaf == 32 else 16)
        )
    if stats_bl is None:
        stats_bl = 2 if leaf >= 32 else 4

    scale = 1.0 / math.sqrt(d)
    nb = n_orig // leaf
    nkeys = nb * leaf
    ntail = n_orig - nkeys
    has_tail = int(ntail > 0)
    kx = min(exact_keys // leaf, nb)
    tile = 64
    q_mult = tile * group
    n_pad = ((n_orig + q_mult - 1) // q_mult) * q_mult
    total_tiles = n_pad // tile

    q_c = q_hnd.contiguous()
    k_c = k_hnd.contiguous()
    v_c = v_hnd.contiguous()
    wt = max(group, min(total_tiles, (win_tiles // group) * group))
    wc = wt // group
    dev = q_hnd.device

    def _buf(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if ws is None:
            return torch.empty(shape, device=dev, dtype=dtype)
        b = ws.get(name)
        if b is None or tuple(b.shape) != shape or b.dtype != dtype or b.device != dev:
            b = torch.empty(shape, device=dev, dtype=dtype)
            ws[name] = b
        return b

    use_perm = int(token_perm is not None and fp8_pv)
    if use_perm:
        perm_buf = token_perm.to(device=dev, dtype=torch.int32).contiguous()
        if int(perm_buf.numel()) != n_orig:
            raise ValueError(f"token_perm length {perm_buf.numel()} != n_orig {n_orig}")
    else:
        perm_buf = None

    k8 = _buf("k8", (h, nkeys, d), torch.int8)
    ks = _buf("ks", (h, nb if per_leaf_ks else nkeys), torch.float32)
    perm_arg = perm_buf if perm_buf is not None else ks
    if per_leaf_ks:
        _quant_k_i8_perleaf_kernel[(h * nb,)](
            k_c, k8, ks, perm_arg, h, nb, n_orig,
            LEAF=leaf, D=d, USE_PERM=use_perm, num_warps=4,
        )
    else:
        _quant_k_i8_pertoken_kernel[(triton.cdiv(h * nkeys, 8),)](
            k_c, k8.view(h * nkeys, d), ks.view(h * nkeys), perm_arg,
            h, nkeys, n_orig, D=d, BR=8, USE_PERM=use_perm, num_warps=4,
        )

    if fp8_pv:
        v_f8, sv, vmean = quantize_v_fp8_smoothed(v_c, buffers=ws, token_perm=perm_buf)
    else:
        v_f8 = sv = vmean = None

    MU_ws = _buf("MU", (h * wc, d), torch.float32)
    G_ws = _buf("G", (h * wc, nb, d), torch.int8)
    VB_ws = _buf("VB", (h * wc, nb, d), torch.float8_e4m3fn if fp8_pv else torch.bfloat16)
    LZ_ws = _buf("LZ", (h * wc, nb), torch.float32)
    SG_ws = _buf("SG", (h * wc, nb), torch.float32)
    SEL_ws = _buf("SEL", (h * wc, nb), torch.float32)
    TOPV_ws = _buf("TOPV", (h * wc, kx), torch.float32)
    TOPI_ws = _buf("TOPI", (h * wc, kx), torch.int64)
    IDX_ws = _buf("IDX", (h * wc, kx), torch.int32)
    EXCL_ws = _buf("EXCL", (h * wc, nb), torch.int8)

    direct_out = splits == 1
    if not direct_out:
        PM_ws = _buf("PM", (h * wt, splits, tile), torch.float32)
        PL_ws = _buf("PL", (h * wt, splits, tile), torch.float32)
        PACC_ws = _buf("PACC", (h * wt, splits, tile, d), torch.float32)
    else:
        PM_ws = PL_ws = PACC_ws = LZ_ws

    if out_bthd is not None:
        out_target = out_bthd
        out_is_bthd = 1
        out_stride_row = int(out_bthd.stride(0))
    else:
        out_target = torch.empty((h, n_orig, d), device=dev, dtype=q_c.dtype)
        out_is_bthd = 0
        out_stride_row = 0

    bn = 64
    bn_near = 64

    for t0 in range(0, total_tiles, wt):
        t1 = min(total_tiles, t0 + wt)
        cur_t = t1 - t0
        cur_c = cur_t // group
        row_start = t0 * tile

        MU = MU_ws[:h * cur_c]
        G = G_ws[:h * cur_c]
        VB = VB_ws[:h * cur_c]
        LZ = LZ_ws[:h * cur_c]
        SG = SG_ws[:h * cur_c]
        SEL = SEL_ws[:h * cur_c]
        TOPV = TOPV_ws[:h * cur_c]
        TOPI = TOPI_ws[:h * cur_c]
        IDX = IDX_ws[:h * cur_c]
        EXCL = EXCL_ws[:h * cur_c]

        _mu_window_kernel[(h, cur_c)](
            q_c, MU, perm_arg, row_start, n_orig, cur_c,
            GROUP_ROWS=group * tile, D=d, USE_PERM=use_perm, num_warps=4,
        )

        blocks = math.ceil(cur_c / stats_bt)
        if use_stats_quant:
            c_stats = _stats_i8_fp8_log2_kernel[(h * blocks, triton.cdiv(nb, stats_bl))](
                MU, k8.view(h * nkeys, d),
                (ks.view(h * nb) if per_leaf_ks else ks.view(h * nkeys)),
                v_f8.view(h * n_orig, d),
                G, LZ, VB, SG, nb, scale,
                D=d, BT=stats_bt, LEAF=leaf, BL=stats_bl,
                BATCH_TILES_PER_HEAD=cur_c,
                BATCH_K8_ROWS=nkeys, BATCH_V_ROWS=n_orig,
                BATCH_TILE_BLOCKS_PER_HEAD=blocks,
                PER_LEAF_KS=int(per_leaf_ks), num_warps=4,
            )
        else:
            c_stats = _stats_bf16_log2_kernel[(h * blocks, triton.cdiv(nb, stats_bl))](
                MU, k_c, v_c, G, LZ, VB, SG,
                nb, scale, D=d, BT=stats_bt, LEAF=leaf, BL=stats_bl,
                BATCH_TILES_PER_HEAD=cur_c, BATCH_KEY_ROWS=n_orig,
                BATCH_TILE_BLOCKS_PER_HEAD=blocks,
                FP8_VB=int(fp8_pv), SV=(sv if fp8_pv else LZ),
                VMEAN=(vmean if fp8_pv else LZ), num_warps=4,
            )
        if meta_out is not None and "stats" not in meta_out:
            meta_out["stats"] = compile_meta(c_stats)

        if sel_mode == "legacy":
            lps_sel = _split(nb, 4, 32)
            _rowmax_log2_direct_kernel[(h * cur_c, triton.cdiv(nb, lps_sel))](
                q_c, MU, G, LZ, SEL, SG, perm_arg, row_start, n_orig, nb, lps_sel,
                BATCH_CENTERS_PER_HEAD=cur_c, T=group * tile, D=d, BN=32,
                USE_PERM=use_perm, num_warps=4, num_stages=1,
            )
        else:
            _sel_norm_log2_kernel[(h * cur_c,)](
                q_c, MU, G, LZ, SEL, SG, perm_arg, row_start, n_orig, nb, sel_peak_weight,
                BATCH_CENTERS_PER_HEAD=cur_c, T=group * tile, D=d, BN=64,
                USE_MASS=int(sel_mode == "mass"), USE_PERM=use_perm,
                num_warps=4, num_stages=2,
            )

        torch.topk(SEL, kx, dim=-1, sorted=False, out=(TOPV, TOPI))
        IDX.copy_(TOPI)
        EXCL.zero_()
        EXCL.scatter_(1, TOPI, 1)

        lps = _split(nb, splits, bn)
        eps = _split(kx * leaf, splits, bn_near)

        c_tile = _tile_fp8_leaf_kernel[(h * cur_t, splits)](
            q_c, MU, G, LZ, VB, EXCL, IDX,
            k8.view(h * nkeys, d),
            (v_f8.view(h * n_orig, d) if fp8_pv else v_c.view(h * n_orig, d)),
            k_c.view(h * n_orig, d),
            (PM_ws if direct_out else PM_ws[:h * cur_t]),
            (PL_ws if direct_out else PL_ws[:h * cur_t]),
            (PACC_ws if direct_out else PACC_ws[:h * cur_t]),
            out_target,
            SG, (ks.view(h * nb) if per_leaf_ks else ks.view(h * nkeys)), perm_arg,
            row_start, n_orig, nb, kx, lps, eps, nkeys, ntail, scale,
            out_stride_row, out_head_offset,
            T=tile, D=d, BN=bn, BN_NEAR=bn_near, LEAF=leaf, GR=group,
            BATCH_TILES_PER_HEAD=cur_t, BATCH_K8_ROWS=nkeys, BATCH_V_ROWS=n_orig,
            PER_LEAF_KS=int(per_leaf_ks), FP8_PV=int(fp8_pv),
            DIRECT_OUT=int(direct_out), OUT_BTHD=out_is_bthd, HAS_TAIL=has_tail,
            DEFER_Q8=has_tail, USE_PERM=use_perm,
            SV=(sv if fp8_pv else LZ), VMEAN=(vmean if fp8_pv else LZ),
            num_warps=warps, num_stages=stages,
        )
        if meta_out is not None and "tile" not in meta_out:
            meta_out["tile"] = compile_meta(c_tile)

        if not direct_out:
            _merge_exp2_fp8_kernel[(h * cur_t,)](
                PM_ws[:h * cur_t], PL_ws[:h * cur_t], PACC_ws[:h * cur_t],
                out_target, perm_arg, row_start, n_orig, out_stride_row, out_head_offset,
                NS=splits, T=tile, D=d, FP8_PV=int(fp8_pv), OUT_BTHD=out_is_bthd,
                USE_PERM=use_perm,
                SV=(sv if fp8_pv else LZ), VMEAN=(vmean if fp8_pv else LZ),
                BATCH_TILES_PER_HEAD=cur_t, num_warps=4,
            )

    return out_target


@torch.inference_mode()
def flat_fp8_leaf_bthd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    heads: int,
    mode: str = "balanced",
    observer=None,
    layout=None,
) -> torch.Tensor:
    """Live H3 adapter entrypoint: BHSD [1, H, S, 128] -> BTHD [1, S, H, 128].

    Invoked only via explicit APL_HTRC_FLAT_DISPATCH=fp8_leaf. Processes heads
    in bounded groups (default 8) with zero-copy BHSD slicing, zero-copy Q reads,
    direct BTHD output writes, and frees all transient buffers before returning.
    """
    _require_triton()
    if torch.is_grad_enabled():
        raise RuntimeError("HTRC FP8-Leaf live backend is inference-only")
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(f"Expected matching 4D BHSD Q/K/V, got {tuple(q.shape)}")
    batch_size, h_total, seq_len, dim = map(int, q.shape)
    if batch_size != 1 or h_total != int(heads) or dim != 128:
        raise ValueError(f"Expected [1, {heads}, S, 128] BHSD, got {tuple(q.shape)}")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("HTRC FP8-Leaf live backend requires BF16 Q/K/V")

    cfg = resolve_live_fp8_leaf_settings(mode)
    dev = q.device
    token_perm = (
        build_video_cube_perm(layout, seq_len, dev)
        if (cfg["tile3d"] and cfg["fp8_pv"] and layout is not None)
        else None
    )
    out = torch.empty((seq_len, h_total, dim), device=dev, dtype=q.dtype)
    t0 = time.perf_counter()
    ws: dict[str, torch.Tensor] = {}
    try:
        hg = min(cfg["head_group"], h_total)
        for begin in range(0, h_total, hg):
            end = min(h_total, begin + hg)
            flat_fp8_leaf_attention(
                q[0, begin:end],
                k[0, begin:end],
                v[0, begin:end],
                leaf=cfg["leaf"],
                exact_keys=cfg["exact_keys"],
                group=cfg["group"],
                splits=cfg["splits"],
                win_tiles=cfg["win_tiles"],
                fp8_pv=cfg["fp8_pv"],
                per_leaf_ks=cfg["per_leaf_ks"],
                stats_quant=cfg["stats_quant"],
                stats_bt=cfg["stats_bt"],
                stats_bl=cfg["stats_bl"],
                sel_mode=cfg["sel_mode"],
                sel_peak_weight=cfg["sel_peak_weight"],
                stages=cfg["tile_stages"],
                warps=cfg["tile_warps"],
                ws=ws,
                out_bthd=out,
                out_head_offset=begin,
                token_perm=token_perm,
            )
    except BaseException:
        del out
        raise
    finally:
        ws.clear()

    if observer is not None:
        observer("htrc_flat_fp8_leaf_dispatch", {
            "backend": "htrc_flat_fp8_leaf_v3",
            "heads": h_total,
            "tokens": seq_len,
            "leaf": cfg["leaf"],
            "group": cfg["group"],
            "exact_keys": cfg["exact_keys"],
            "fp8_pv": cfg["fp8_pv"],
            "stats_quant": cfg["stats_quant"],
            "sel_mode": cfg["sel_mode"],
            "sel_peak_weight": cfg["sel_peak_weight"],
            "win_tiles": cfg["win_tiles"],
            "tile_warps": cfg["tile_warps"],
            "tile_stages": cfg["tile_stages"],
            "head_group": cfg["head_group"],
            "call_wall_ms": (time.perf_counter() - t0) * 1000.0,
            "free_bytes": torch.cuda.mem_get_info(dev)[0],
            "ts_perf": time.perf_counter(),
        })
    return out.unsqueeze(0)
