"""Opt-in HTRC Flat research kernels: LEAF=32/64, fused 2-pass FP8 V-smoothing PV,
BF16 log2 stats, per-leaf INT8 K scale, and splits=1 direct output epilogue.

Does NOT modify or replace default HTRC Flat (h3/htrc_flat_triton.py), DirectFlow
Graph defaults, or ComfyUI production routing. Quality oracle is exact FP32 dense
attention (TF32 disabled), not bit-exact parity with legacy LEAF=16/BF16-PV Flat.
"""
from __future__ import annotations

import math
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


if triton is not None:

    @triton.jit
    def _quant_k_i8_pertoken_kernel(KBF, K8, KS, N, D: tl.constexpr, BR: tl.constexpr):
        rr = tl.program_id(0) * BR + tl.arange(0, BR)
        dd = tl.arange(0, D)
        active = rr < N
        k = tl.load(KBF + rr[:, None] * D + dd[None, :], mask=active[:, None], other=0.0).to(tl.float32)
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
    def _quant_k_i8_perleaf_kernel(KBF, K8, KS_LEAF, H, NB, LEAF: tl.constexpr, D: tl.constexpr):
        """Quantize each contiguous [LEAF, D] key block with one FP32 scale."""
        pid = tl.program_id(0)
        h = pid // NB
        l = pid % NB
        s = tl.arange(0, LEAF)
        d = tl.arange(0, D)
        base = (h * NB + l) * LEAF
        k = tl.load(KBF + (base + s)[:, None] * D + d[None, :]).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(k)) * (1.0 / 127.0), 1.0e-20)
        x = tl.div_rn(k, sc)
        nearest = tl.inline_asm_elementwise(
            asm="cvt.rni.s32.f32 $0, $1;",
            constraints="=r,f",
            args=[x], dtype=tl.int32, is_pure=True, pack=1,
        )
        quant = tl.minimum(tl.maximum(nearest, -127), 127).to(tl.int8)
        tl.store(K8 + (base + s)[:, None] * D + d[None, :], quant)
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
    def _v_quant_fp8_kernel(V, VMEAN, SV, VF8, N, BR: tl.constexpr, D: tl.constexpr):
        """Pass 2: quantize centered V [H, N, D] -> float8e4nv with per-channel SV [H, D]."""
        h = tl.program_id(0)
        b = tl.program_id(1)
        r = b * BR + tl.arange(0, BR)
        d = tl.arange(0, D)
        m = r < N
        vmean = tl.load(VMEAN + h * D + d)
        inv_sv = 1.0 / tl.load(SV + h * D + d)
        off = (h * N + r)[:, None] * D + d[None, :]
        x = tl.load(V + off, mask=m[:, None], other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum((x - vmean[None, :]) * inv_sv[None, :], -448.0), 448.0)
        tl.store(VF8 + off, q.to(tl.float8e4nv), mask=m[:, None])

    @triton.jit
    def _stats_bf16_log2_kernel(
        MU, K, V, G, LZ, VB, SG, nb, scale,
        D: tl.constexpr, BT: tl.constexpr, LEAF: tl.constexpr, BL: tl.constexpr,
        BATCH_TILES_PER_HEAD: tl.constexpr,
        BATCH_KEY_ROWS: tl.constexpr,
        BATCH_TILE_BLOCKS_PER_HEAD: tl.constexpr,
        FP8_VB: tl.constexpr = 0, SV=None, VMEAN=None,
    ):
        """Leaf cumulants using BF16 Tensor Cores, log2/exp2, and optional FP8 e4m3 VB."""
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
    def _rowmax_log2_kernel(
        Q, MU, G, LZ, SEL, SG, nb, lps,
        T: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
    ):
        """Base-2 aligned rowmax selector matching _stats_bf16_log2_kernel LZ."""
        t = tl.program_id(0)
        sp = tl.program_id(1)
        r = tl.arange(0, T)
        d = tl.arange(0, D)
        q = tl.load(Q + (t * T + r)[:, None] * D + d[None, :]).to(tl.float32)
        mu = tl.load(MU + t * D + d)
        dq = q - mu[None, :]
        sdq = tl.maximum(tl.max(tl.abs(dq), axis=1) * (1.0 / 127.0), 1.0e-20)
        x = dq / sdq[:, None]
        dq8 = tl.where(x >= 0, x + 0.5, x - 0.5).to(tl.int8)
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
            tl.store(SEL + t * nb + c, tl.max(sc, axis=0) + lz, mask=cm)

    @triton.jit
    def _tile_fp8_leaf_kernel(
        Q, MU, G, LZ, VB, EXCL, IDX, K, V, PM, PL, PACC, OUT, SG, KS,
        nb, kx, lps, eps, scale,
        T: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BN_NEAR: tl.constexpr,
        LEAF: tl.constexpr, GR: tl.constexpr,
        BATCH_TILES_PER_HEAD: tl.constexpr, BATCH_KEY_ROWS: tl.constexpr,
        PER_LEAF_KS: tl.constexpr = 1,
        FP8_PV: tl.constexpr = 1,
        DIRECT_OUT: tl.constexpr = 1,
        SV=None, VMEAN=None,
    ):
        """Optimized HTRC Flat Tile kernel with exp2/log2, hoisted scales,
        zero-in-loop-dequant FP8 PV, contiguous LEAF==BN_NEAR blocks, and direct output.
        """
        t = tl.program_id(0)
        head = t // BATCH_TILES_PER_HEAD
        key_base = head * BATCH_KEY_ROWS
        gt = t // GR
        sp = tl.program_id(1)
        ns = tl.num_programs(1)
        r = tl.arange(0, T)
        d = tl.arange(0, D)

        q = tl.load(Q + (t * T + r)[:, None] * D + d[None, :]).to(tl.float32)
        mu = tl.load(MU + gt * D + d)
        dq = q - mu[None, :]

        sdq = tl.maximum(tl.max(tl.abs(dq), axis=1) * (1.0 / 127.0), 1.0e-20)
        xdq = dq / sdq[:, None]
        dq8 = tl.where(xdq >= 0, xdq + 0.5, xdq - 0.5).to(tl.int8)
        sdq_log2 = sdq * 1.4426950408889634

        sq = tl.maximum(tl.max(tl.abs(q), axis=1) * (1.0 / 127.0), 1.0e-20)
        xq = q / sq[:, None]
        q8 = tl.where(xq >= 0, xq + 0.5, xq - 0.5).to(tl.int8)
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

        if LEAF == BN_NEAR:
            l_lo = sp * (eps // LEAF)
            l_hi = tl.minimum(kx, l_lo + (eps // LEAF))
            s_off = tl.arange(0, LEAF)
            for li in range(l_lo, l_hi):
                leaf = tl.load(IDX + gt * kx + li)
                tok = leaf * LEAF + s_off
                kk = tl.load(K + (key_base + tok)[:, None] * D + d[None, :])
                vv = tl.load(V + (key_base + tok)[:, None] * D + d[None, :])
                if PER_LEAF_KS:
                    ksc = tl.load(KS + head * nb + leaf)
                    sc = tl.dot(q8, tl.trans(kk)).to(tl.float32) * (sq_scale_log2 * ksc)[:, None]
                else:
                    ksc = tl.load(KS + key_base + tok)
                    sc = tl.dot(q8, tl.trans(kk)).to(tl.float32) * (sq_scale_log2[:, None] * ksc[None, :])
                m_new = tl.maximum(m_i, tl.max(sc, axis=1))
                m_s = tl.where(m_new == float("-inf"), 0.0, m_new)
                p = tl.math.exp2(sc - m_s[:, None])
                alpha = tl.math.exp2(m_i - m_s)
                l_i = l_i * alpha + tl.sum(p, axis=1)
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
                kk = tl.load(K + (key_base + tok)[:, None] * D + d[None, :], mask=jm[:, None], other=0.0)
                vv = tl.load(V + (key_base + tok)[:, None] * D + d[None, :], mask=jm[:, None], other=0.0)
                if PER_LEAF_KS:
                    ksc = tl.load(KS + head * nb + leaf, mask=jm, other=0.0)
                else:
                    ksc = tl.load(KS + key_base + tok, mask=jm, other=0.0)
                sc = tl.dot(q8, tl.trans(kk)).to(tl.float32) * (sq_scale_log2[:, None] * ksc[None, :])
                sc = tl.where(jm[None, :], sc, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(sc, axis=1))
                m_s = tl.where(m_new == float("-inf"), 0.0, m_new)
                p = tl.math.exp2(sc - m_s[:, None])
                alpha = tl.math.exp2(m_i - m_s)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                if FP8_PV:
                    p_f8 = (p * 448.0).to(tl.float8e4nv)
                    acc = tl.dot(p_f8, vv, acc=acc * alpha[:, None])
                else:
                    acc = tl.dot(p.to(tl.bfloat16), vv, acc=acc * alpha[:, None])
                m_i = m_new

        if DIRECT_OUT:
            out = acc / tl.maximum(l_i, 1.0e-30)[:, None]
            if FP8_PV:
                sv = tl.load(SV + head * D + d)
                vm = tl.load(VMEAN + head * D + d)
                out = out * (sv[None, :] * (1.0 / 448.0)) + vm[None, :]
            tl.store(OUT + (t * T + r)[:, None] * D + d[None, :], out.to(OUT.dtype.element_ty))
        else:
            base = t * ns + sp
            tl.store(PM + base * T + r, m_i)
            tl.store(PL + base * T + r, l_i)
            tl.store(PACC + (base * T + r)[:, None] * D + d[None, :], acc)

    @triton.jit
    def _merge_exp2_fp8_kernel(
        PM, PL, PACC, OUT, NS: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
        FP8_PV: tl.constexpr = 1, SV=None, VMEAN=None,
        BATCH_TILES_PER_HEAD: tl.constexpr = 1,
    ):
        t = tl.program_id(0)
        r = tl.arange(0, T)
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
            head = t // BATCH_TILES_PER_HEAD
            sv = tl.load(SV + head * D + d)
            vm = tl.load(VMEAN + head * D + d)
            out = out * (sv[None, :] * (1.0 / 448.0)) + vm[None, :]
        tl.store(OUT + (t * T + r)[:, None] * D + d[None, :], out.to(OUT.dtype.element_ty))


def quantize_v_fp8_smoothed(
    v_hnd: torch.Tensor,
    *,
    chunk: int = 256,
    buffers: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 2-pass Triton V-smoothing + per-channel float8_e4m3fn quantization.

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
    _v_quant_fp8_kernel[(h, triton.cdiv(n, 64))](
        v_c, vmean, sv, vf8, n, BR=64, D=d, num_warps=4
    )
    return vf8, sv, vmean


@torch.inference_mode()
def flat_fp8_leaf_attention(
    q_hnd: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
    *,
    leaf: int = 64,
    exact_keys: int = 8192,
    group: int = 1,
    splits: int = 1,
    win_tiles: int = 32,
    fp8_pv: bool = True,
    per_leaf_ks: bool = True,
    stats_bt: int = 16,
    stats_bl: int = 2,
    stages: int = 2,
    warps: int = 4,
    ws: dict[str, torch.Tensor] | None = None,
    meta_out: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Opt-in multi-head HTRC Flat attention over [H, N, 128] BF16 CUDA tensors.

    N must be divisible by leaf (trailing keys < leaf are not handled here; use a
    separate tail merger if unaligned).
    """
    _require_triton()
    if q_hnd.ndim != 3 or k_hnd.shape != q_hnd.shape or v_hnd.shape != q_hnd.shape:
        raise ValueError("Expected matching CUDA [H, N, 128] Q, K, V tensors")
    if not (q_hnd.is_cuda and k_hnd.is_cuda and v_hnd.is_cuda):
        raise ValueError("Q, K, V must be CUDA tensors")
    h, n_orig, d = map(int, q_hnd.shape)
    validate_config(leaf=leaf, group=group, splits=splits, exact_keys=exact_keys, dim=d)
    if n_orig % leaf != 0:
        raise ValueError(f"Sequence length N={n_orig} must be divisible by leaf={leaf}")

    scale = 1.0 / math.sqrt(d)
    nb = n_orig // leaf
    kx = min(exact_keys // leaf, nb)
    tile = 64
    q_mult = tile * group
    n_pad = ((n_orig + q_mult - 1) // q_mult) * q_mult
    total_tiles = n_pad // tile

    q_pad = (
        torch.cat([q_hnd, q_hnd[:, -1:, :].expand(-1, n_pad - n_orig, -1)], dim=1).contiguous()
        if n_pad > n_orig
        else q_hnd.contiguous()
    )
    k_main = k_hnd.contiguous()
    v_main = v_hnd.contiguous()
    q_tiles = q_pad.view(h, total_tiles, tile, d)
    wt = max(group, (win_tiles // group) * group)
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

    k8 = _buf("k8", (h, n_orig, d), torch.int8)
    ks = _buf("ks", (h, nb if per_leaf_ks else n_orig), torch.float32)
    if per_leaf_ks:
        _quant_k_i8_perleaf_kernel[(h * nb,)](k_main, k8, ks, h, nb, LEAF=leaf, D=d, num_warps=4)
    else:
        _quant_k_i8_pertoken_kernel[(triton.cdiv(h * n_orig, 8),)](
            k_main.view(h * n_orig, d), k8.view(h * n_orig, d), ks.view(h * n_orig),
            h * n_orig, D=d, BR=8, num_warps=4,
        )

    if fp8_pv:
        v_f8, sv, vmean = quantize_v_fp8_smoothed(v_main, buffers=ws)
    else:
        v_f8 = sv = vmean = None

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

    out_full = _buf("out_full", (h, total_tiles, tile, d), torch.bfloat16)
    out_w_ws = _buf("out_w", (h * wt, tile, d), torch.bfloat16)
    bn = 64
    bn_near = 64

    for t0 in range(0, total_tiles, wt):
        t1 = min(total_tiles, t0 + wt)
        cur_t = t1 - t0
        cur_c = cur_t // group
        q_win = q_tiles[:, t0:t1, :, :].contiguous()
        mu_win = q_win.view(h, cur_c, group * tile, d).mean(dim=2, dtype=torch.float32).contiguous()

        G = G_ws[:h * cur_c]
        VB = VB_ws[:h * cur_c]
        LZ = LZ_ws[:h * cur_c]
        SG = SG_ws[:h * cur_c]
        SEL = SEL_ws[:h * cur_c]
        TOPV = TOPV_ws[:h * cur_c]
        TOPI = TOPI_ws[:h * cur_c]
        IDX = IDX_ws[:h * cur_c]
        EXCL = EXCL_ws[:h * cur_c]

        blocks = math.ceil(cur_c / stats_bt)
        c_stats = _stats_bf16_log2_kernel[(h * blocks, triton.cdiv(nb, stats_bl))](
            mu_win.view(h * cur_c, d), k_main, v_main, G, LZ, VB, SG,
            nb, scale, D=d, BT=stats_bt, LEAF=leaf, BL=stats_bl,
            BATCH_TILES_PER_HEAD=cur_c, BATCH_KEY_ROWS=n_orig,
            BATCH_TILE_BLOCKS_PER_HEAD=blocks,
            FP8_VB=int(fp8_pv), SV=(sv if fp8_pv else LZ),
            VMEAN=(vmean if fp8_pv else LZ), num_warps=4,
        )
        if meta_out is not None and "stats" not in meta_out:
            meta_out["stats"] = compile_meta(c_stats)

        lps_sel = _split(nb, 4, 32)
        _rowmax_log2_kernel[(h * cur_c, triton.cdiv(nb, lps_sel))](
            q_win.view(h * cur_c, group * tile, d), mu_win.view(h * cur_c, d),
            G, LZ, SEL, SG, nb, lps_sel, T=group * tile, D=d, BN=32,
            num_warps=4, num_stages=1,
        )

        torch.topk(SEL, kx, dim=-1, sorted=False, out=(TOPV, TOPI))
        IDX.copy_(TOPI)
        EXCL.zero_()
        EXCL.scatter_(1, TOPI, 1)

        lps = _split(nb, splits, bn)
        eps = _split(kx * leaf, splits, bn_near)
        out_win = out_w_ws[:h * cur_t]

        c_tile = _tile_fp8_leaf_kernel[(h * cur_t, splits)](
            q_win.view(h * cur_t, tile, d), mu_win.view(h * cur_c, d),
            G, LZ, VB, EXCL, IDX,
            k8.view(h * n_orig, d),
            (v_f8.view(h * n_orig, d) if fp8_pv else v_main.view(h * n_orig, d)),
            (PM_ws if direct_out else PM_ws[:h * cur_t]),
            (PL_ws if direct_out else PL_ws[:h * cur_t]),
            (PACC_ws if direct_out else PACC_ws[:h * cur_t]),
            (out_win if direct_out else LZ),
            SG, (ks.view(h * nb) if per_leaf_ks else ks.view(h * n_orig)),
            nb, kx, lps, eps, scale,
            T=tile, D=d, BN=bn, BN_NEAR=bn_near, LEAF=leaf, GR=group,
            BATCH_TILES_PER_HEAD=cur_t, BATCH_KEY_ROWS=n_orig,
            PER_LEAF_KS=int(per_leaf_ks), FP8_PV=int(fp8_pv),
            DIRECT_OUT=int(direct_out),
            SV=(sv if fp8_pv else LZ), VMEAN=(vmean if fp8_pv else LZ),
            num_warps=warps, num_stages=stages,
        )
        if meta_out is not None and "tile" not in meta_out:
            meta_out["tile"] = compile_meta(c_tile)

        if direct_out:
            out_full[:, t0:t1].copy_(out_win.view(h, cur_t, tile, d))
        else:
            _merge_exp2_fp8_kernel[(h * cur_t,)](
                PM_ws[:h * cur_t], PL_ws[:h * cur_t], PACC_ws[:h * cur_t],
                out_win, NS=splits, T=tile, D=d, FP8_PV=int(fp8_pv),
                SV=(sv if fp8_pv else LZ), VMEAN=(vmean if fp8_pv else LZ),
                BATCH_TILES_PER_HEAD=cur_t, num_warps=4,
            )
            out_full[:, t0:t1].copy_(out_win.view(h, cur_t, tile, d))

    return out_full.view(h, n_pad, d)[:, :n_orig, :].clone()
