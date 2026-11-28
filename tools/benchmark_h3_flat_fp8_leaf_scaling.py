"""Reproducible scaling + multi-block quality benchmark for h3/htrc_flat_fp8_leaf.py.

Default mode is --plan-only (safe on CPU, no CUDA work). Pass --execute on RTX 5070 Ti
to run warmed CUDA-Event speed sweeps across N=18,688 / 40,704 / 81,920 and multi-block
FP32 exact dense quality checks on real H3 full-Q captures.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h3 import htrc_flat_fp8_leaf as fp8_leaf

DEFAULT_CAPTURE_DIR = Path(r"D:\ComfyOutput\H3\math_probe\20260926-201504")
DEFAULT_OUT = Path(r"D:\ComfyOutput\H3\math_probe\flat_fp8_leaf_scaling.json")

CONFIGS: list[tuple[str, dict]] = [
    ("leaf16_bal512_fp8pv_s1_g4", dict(leaf=16, exact_keys=8192, group=4, splits=1, win_tiles=32, fp8_pv=True, per_leaf_ks=False, stats_bl=4)),
    ("leaf32_8k_fp8pv_s1_g1", dict(leaf=32, exact_keys=8192, group=1, splits=1, win_tiles=32, fp8_pv=True, per_leaf_ks=True, stats_bl=2)),
    ("leaf32_8k_fp8pv_s1_g2", dict(leaf=32, exact_keys=8192, group=2, splits=1, win_tiles=64, fp8_pv=True, per_leaf_ks=True, stats_bl=2)),
    ("leaf32_8k_fp8pv_s1_g4", dict(leaf=32, exact_keys=8192, group=4, splits=1, win_tiles=64, fp8_pv=True, per_leaf_ks=True, stats_bl=2)),
    ("leaf64_8k_bf16pv_s1_g1", dict(leaf=64, exact_keys=8192, group=1, splits=1, win_tiles=32, fp8_pv=False, per_leaf_ks=True, stats_bl=2)),
    ("leaf64_8k_fp8pv_s1_g1", dict(leaf=64, exact_keys=8192, group=1, splits=1, win_tiles=32, fp8_pv=True, per_leaf_ks=True, stats_bl=2)),
    ("leaf64_8k_fp8pv_s1_g2", dict(leaf=64, exact_keys=8192, group=2, splits=1, win_tiles=64, fp8_pv=True, per_leaf_ks=True, stats_bl=2)),
    ("leaf64_4k_fp8pv_s1_g1", dict(leaf=64, exact_keys=4096, group=1, splits=1, win_tiles=32, fp8_pv=True, per_leaf_ks=True, stats_bl=2)),
    ("leaf64_4k_fp8pv_s1_g2", dict(leaf=64, exact_keys=4096, group=2, splits=1, win_tiles=64, fp8_pv=True, per_leaf_ks=True, stats_bl=2)),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--execute", action="store_true", help="Run GPU benchmarks (default is plan-only)")
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--heads", type=int, default=8)
    return p.parse_args(argv)


def build_plan(args: argparse.Namespace) -> dict:
    for name, kw in CONFIGS:
        fp8_leaf.validate_config(
            leaf=kw["leaf"], group=kw["group"], splits=kw["splits"],
            exact_keys=kw["exact_keys"], dim=128,
        )
    return {
        "status": "PLANNED_ONLY",
        "capture_dir": str(args.capture_dir),
        "lengths": [18688, 40704, 81920],
        "heads": int(args.heads),
        "warmups": int(args.warmups),
        "rounds": int(args.rounds),
        "configs": [{"name": n, **kw} for n, kw in CONFIGS],
    }


def _exact_fp32_oracle(q_hnd, k_hnd, v_hnd, sample_idx):
    import torch
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        qf = q_hnd[:, sample_idx, :].float()
        kf, vf = k_hnd.float(), v_hnd.float()
        scale = 1.0 / math.sqrt(qf.shape[-1])
        outs = []
        for h in range(qf.shape[0]):
            probs = torch.softmax(torch.matmul(qf[h], kf[h].transpose(0, 1)) * scale, dim=-1)
            outs.append(torch.matmul(probs, vf[h]))
        return torch.stack(outs, dim=0)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def _rel_metrics(out_hnd, ref_hsd, sample_idx):
    import torch
    import torch.nn.functional as F
    sel = out_hnd[:, sample_idx, :].float()
    ref = ref_hsd.float()
    if not torch.isfinite(sel).all():
        return {"finite": False}
    diff = sel - ref
    glob = float((torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref).clamp_min(1e-20)).item()) * 100.0
    per_h = [
        float((torch.linalg.vector_norm(diff[i]) / torch.linalg.vector_norm(ref[i]).clamp_min(1e-20)).item()) * 100.0
        for i in range(sel.shape[0])
    ]
    cos = float(F.cosine_similarity(sel.reshape(-1, sel.shape[-1]), ref.reshape(-1, ref.shape[-1]), dim=-1).mean().item())
    return {
        "finite": True,
        "global_rel_l2_pct": round(glob, 4),
        "max_head_rel_l2_pct": round(max(per_h), 4),
        "per_head_rel_l2_pct": [round(x, 4) for x in per_h],
        "mean_cosine": round(cos, 6),
    }


def _time_events(fn, warmups: int, rounds: int):
    import torch
    out = None
    for _ in range(warmups):
        out = fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = fn()
        e.record()
        torch.cuda.synchronize()
        times.append(float(s.elapsed_time(e)))
    return float(statistics.median(times)), [round(x, 4) for x in times], out


def _resize_real_qkv(cap: dict, n: int, h: int, device):
    q0 = cap["q_qhd"].permute(1, 0, 2).contiguous()
    k0 = cap["k_khd"].permute(1, 0, 2).contiguous()
    v0 = cap["v_khd"].permute(1, 0, 2).contiguous()

    def _fit(t):
        if n > t.shape[1]:
            t = t.repeat(1, (n + t.shape[1] - 1) // t.shape[1], 1)
        t = t[:, :n, :]
        if h > t.shape[0]:
            t = t.repeat((h + t.shape[0] - 1) // t.shape[0], 1, 1)
        return t[:h].to(device).contiguous()

    return _fit(q0), _fit(k0), _fit(v0)


def execute_gpu(args: argparse.Namespace) -> dict:
    import torch
    try:
        import comfy_kitchen as ck
    except ImportError:
        ck = None

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for --execute")
    device = torch.device("cuda")

    caps = []
    for p in sorted(args.capture_dir.glob("attention_block_*_call_01.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        if "q_qhd" in d and d["q_qhd"].shape[0] >= 40704:
            caps.append((p.name, d))
        if len(caps) >= 3:
            break
    if not caps:
        raise FileNotFoundError(f"No 40k full-Q captures found in {args.capture_dir}")

    report = {
        "status": "MEASURED",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "speed_benchmarks": [],
        "multi_block_quality": [],
    }
    cap0_name, cap0 = caps[0]

    for n, do_q in [(18688, True), (40704, True), (81920, False)]:
        q, k, v = _resize_real_qkv(cap0, n, int(args.heads), device)
        sample_idx = torch.linspace(0, n - 1, 64, device=device).long()
        ref = _exact_fp32_oracle(q[:4], k[:4], v[:4], sample_idx) if do_q else None
        entry = {"N": n, "H": int(args.heads), "capture": cap0_name, "rows": []}

        if ck is not None:
            q4d, k4d, v4d = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            qb = q.transpose(0, 1).unsqueeze(0).contiguous()
            kb = k.transpose(0, 1).unsqueeze(0).contiguous()
            vb = v.transpose(0, 1).unsqueeze(0).contiguous()
            for bname, fn, lay in [
                ("ck_int8_dense", lambda: ck.int8_attention(q4d, k4d, v4d), "bhsd"),
                ("ck_sol_tau0", lambda: ck.sol_attn(qb, kb, vb, tau=0.0), "bthd"),
                ("ck_sol_tau1", lambda: ck.sol_attn(qb, kb, vb, tau=1.0), "bthd"),
            ]:
                med, samps, out = _time_events(fn, args.warmups, args.rounds)
                qm = _rel_metrics(out[0, :4] if lay == "bhsd" else out[0, :, :4, :].transpose(0, 1), ref, sample_idx) if do_q else None
                entry["rows"].append({"name": bname, "median_ms": round(med, 3), "samples_ms": samps, "quality": qm})
            del q4d, k4d, v4d, qb, kb, vb

        for name, kw in CONFIGS:
            ws: dict = {}
            meta: dict = {}
            med, samps, out = _time_events(
                lambda: fp8_leaf.flat_fp8_leaf_attention(q, k, v, ws=ws, meta_out=meta, **kw),
                args.warmups, args.rounds,
            )
            qm = _rel_metrics(out[:4], ref, sample_idx) if do_q else None
            entry["rows"].append({
                "name": name, "median_ms": round(med, 3), "samples_ms": samps,
                "quality": qm, "compile_meta": meta,
            })
            del out, ws
            torch.cuda.empty_cache()

        report["speed_benchmarks"].append(entry)
        del q, k, v, ref
        gc.collect()
        torch.cuda.empty_cache()

    for cname, cap in caps[1:]:
        q, k, v = _resize_real_qkv(cap, 40704, 4, device)
        sample_idx = torch.linspace(0, 40703, 64, device=device).long()
        ref = _exact_fp32_oracle(q, k, v, sample_idx)
        mb = {"capture": cname, "N": 40704, "rows": []}
        for name, kw in CONFIGS:
            out = fp8_leaf.flat_fp8_leaf_attention(q, k, v, **kw)
            mb["rows"].append({"name": name, "quality": _rel_metrics(out, ref, sample_idx)})
            del out
        report["multi_block_quality"].append(mb)
        del q, k, v, ref
        gc.collect()
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.execute:
        plan = build_plan(args)
        print(json.dumps(plan, indent=2))
        return 0
    report = execute_gpu(args)
    print(f"Wrote {args.out} ({len(report['speed_benchmarks'])} lengths, {len(report['multi_block_quality'])} extra blocks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
