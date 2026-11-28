"""CPU-only mathematical and contract tests for h3/htrc_flat_fp8_leaf.py."""
from __future__ import annotations

import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h3 import htrc_flat_fp8_leaf as fp8_leaf
from tools import benchmark_h3_flat_fp8_leaf_scaling as bench


class TestHTRCFlatFP8LeafCPU(unittest.TestCase):
    def test_centered_absmax_identity_is_exact(self):
        """max_t |v_t - mean| == max(max_t v_t - mean, mean - min_t v_t)."""
        rng = np.random.default_rng(20261128)
        v = rng.normal(loc=3.5, scale=2.0, size=(4, 1024, 128)).astype(np.float64)
        v_mean = v.mean(axis=1)
        direct_amax = np.abs(v - v_mean[:, None, :]).max(axis=1)
        two_pass_amax = np.maximum(v.max(axis=1) - v_mean, v_mean - v.min(axis=1))
        np.testing.assert_allclose(two_pass_amax, direct_amax, rtol=1e-12, atol=1e-12)

    def test_v_smoothing_and_constant_448_scaling_softmax_invariance(self):
        """Scaling probabilities by 448 and shifting V by v_mean cancels exactly."""
        rng = np.random.default_rng(1128)
        logits = rng.normal(size=(16, 128))
        logits -= logits.max(axis=-1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=-1, keepdims=True)
        v = rng.normal(loc=-2.0, scale=1.5, size=(128, 32))

        ref = p @ v
        v_mean = v.mean(axis=0)
        v_centered = v - v_mean[None, :]
        sv = np.maximum(np.abs(v_centered).max(axis=0) / 448.0, 1e-20)
        v_scaled = v_centered / sv[None, :]

        # Simulate online accumulation with P*448 and single epilogue rescaling
        acc = (p * 448.0) @ v_scaled
        reconstructed = acc * (sv[None, :] / 448.0) + v_mean[None, :]
        np.testing.assert_allclose(reconstructed, ref, rtol=1e-12, atol=1e-12)

    def test_log2_exp2_matches_natural_softmax(self):
        rng = np.random.default_rng(7)
        q = rng.normal(size=(8, 16))
        k = rng.normal(size=(64, 16))
        scale = 1.0 / math.sqrt(16)
        nat = (q @ k.T) * scale
        nat -= nat.max(axis=-1, keepdims=True)
        p_nat = np.exp(nat)
        p_nat /= p_nat.sum(axis=-1, keepdims=True)

        l2 = (q @ k.T) * (scale * fp8_leaf.LOG2E)
        l2 -= l2.max(axis=-1, keepdims=True)
        p_l2 = np.exp2(l2)
        p_l2 /= p_l2.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(p_l2, p_nat, rtol=1e-12, atol=1e-12)

    def test_validate_config_contracts(self):
        fp8_leaf.validate_config(leaf=64, group=1, splits=1, exact_keys=8192, dim=128)
        fp8_leaf.validate_config(leaf=32, group=4, splits=1, exact_keys=8192, dim=128)
        with self.assertRaises(ValueError):
            fp8_leaf.validate_config(leaf=24, group=1, splits=1, exact_keys=8192, dim=128)
        with self.assertRaises(ValueError):
            fp8_leaf.validate_config(leaf=64, group=8, splits=1, exact_keys=8192, dim=128)
        with self.assertRaises(ValueError):
            fp8_leaf.validate_config(leaf=64, group=1, splits=0, exact_keys=8192, dim=128)
        with self.assertRaises(ValueError):
            fp8_leaf.validate_config(leaf=64, group=1, splits=1, exact_keys=100, dim=128)
        with self.assertRaises(ValueError):
            fp8_leaf.validate_config(leaf=64, group=1, splits=1, exact_keys=8192, dim=64)

    def test_benchmark_default_is_plan_only_and_validates(self):
        args = bench.parse_args([])
        self.assertFalse(args.execute)
        plan = bench.build_plan(args)
        self.assertEqual(plan["status"], "PLANNED_ONLY")
        self.assertEqual(plan["lengths"], [18688, 40704, 81920])
        self.assertGreaterEqual(len(plan["configs"]), 6)

    def test_default_production_triton_untouched(self):
        """Ensure legacy htrc_flat_triton.py does not import the opt-in module."""
        src = (ROOT / "h3" / "htrc_flat_triton.py").read_text(encoding="utf-8")
        self.assertNotIn("htrc_flat_fp8_leaf", src)

    def test_cli_plan_only_subprocess(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "benchmark_h3_flat_fp8_leaf_scaling.py")],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('"status": "PLANNED_ONLY"', res.stdout)

    def test_convex_combination_invariance_for_quantized_stats_vb(self):
        """Convex combination w @ V_f8 equals (w @ V - v_mean) / sv directly."""
        rng = np.random.default_rng(2026112802)
        v = rng.normal(loc=4.0, scale=2.5, size=(64, 128))
        logits = rng.normal(size=(8, 64))
        logits -= logits.max(axis=-1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=-1, keepdims=True)

        v_mean = v.mean(axis=0)
        sv = np.maximum(np.abs(v - v_mean[None, :]).max(axis=0) / 448.0, 1e-20)
        v_scaled = (v - v_mean[None, :]) / sv[None, :]

        vb_direct = w @ v_scaled
        vb_from_bf16 = ((w @ v) - v_mean[None, :]) / sv[None, :]
        np.testing.assert_allclose(vb_direct, vb_from_bf16, rtol=1e-12, atol=1e-12)
        self.assertLessEqual(np.abs(vb_direct).max(), 448.0 + 1e-9)

    def test_sel_mass_eliminates_single_row_logit_dominance(self):
        """Per-row softmax normalization stops 1 high-offset outlier row from hijacking top-k."""
        # 64 query rows, 8 leaves:
        # Row 0 has huge +30 offset peaking on leaf 0, slight score on leaf 1.
        # Rows 1..63 all peak strongly on leaf 2 with normal logit scale (~5).
        scores = np.zeros((64, 8), dtype=np.float64)
        scores[0, :] = 30.0
        scores[0, 0] = 35.0
        scores[0, 1] = 31.0
        scores[1:, :] = 0.0
        scores[1:, 2] = 10.0

        # Legacy unnormalized rowmax puts leaves 0 and 1 ahead of leaf 2 (31 > 10)
        legacy_sel = scores.max(axis=0)
        self.assertGreater(legacy_sel[1], legacy_sel[2])

        # Normalized mass + 4*peak puts leaf 2 (#1 for 63 rows) far ahead of leaf 1
        shifted = scores - scores.max(axis=1, keepdims=True)
        p = np.exp2(shifted)
        p /= p.sum(axis=1, keepdims=True)
        mass_sel = p.sum(axis=0) + 4.0 * p.max(axis=0)
        self.assertGreater(mass_sel[2], mass_sel[0])
        self.assertGreater(mass_sel[2], mass_sel[1])
        self.assertGreater(mass_sel[0], mass_sel[1])

    def test_build_video_cube_perm_bijection_and_attention_invariance(self):
        """4x4x4 video cube permutation is an exact bijection and preserves exact attention."""
        import types
        import torch

        # Video grid (5, 6, 8) = 240 tokens + 19 prefix text tokens = 259 total (unaligned)
        layout = types.SimpleNamespace(
            seq_len=259,
            signature=(19, 5, 12, 16, 0),
            segments=[(0, 19, "text"), (19, 259, "video")],
        )
        perm = fp8_leaf.build_video_cube_perm(layout, 259, "cpu")
        self.assertIsNotNone(perm)
        self.assertEqual(tuple(perm.shape), (259,))
        self.assertTrue(torch.equal(torch.sort(perm).values, torch.arange(259, dtype=torch.int32)))
        # First 240 slots are video tokens [19..258], last 19 slots are text [0..18]
        self.assertGreaterEqual(int(perm[:240].min()), 19)
        self.assertTrue(torch.equal(perm[240:], torch.arange(19, dtype=torch.int32)))

        # Verify exact attention invariance under perm gather + scatter back
        rng = np.random.default_rng(2026112803)
        q = rng.normal(size=(259, 16))
        k = rng.normal(size=(259, 16))
        v = rng.normal(size=(259, 16))
        def exact_attn(qq, kk, vv):
            s = (qq @ kk.T) / math.sqrt(16)
            s -= s.max(axis=-1, keepdims=True)
            p = np.exp(s); p /= p.sum(axis=-1, keepdims=True)
            return p @ vv
        ref = exact_attn(q, k, v)
        p_np = perm.numpy()
        y_perm = exact_attn(q[p_np], k[p_np], v[p_np])
        y = np.empty_like(y_perm)
        y[p_np] = y_perm
        np.testing.assert_allclose(y, ref, rtol=1e-12, atol=1e-12)

    def test_resolve_live_settings_defaults_and_opt_in_dispatch(self):
        cfg = fp8_leaf.resolve_live_fp8_leaf_settings("balanced")
        self.assertEqual(cfg["leaf"], 64)
        self.assertEqual(cfg["group"], 1)
        self.assertEqual(cfg["exact_keys"], 5120)
        self.assertEqual(cfg["head_group"], 4)
        self.assertEqual(cfg["win_tiles"], 128)
        self.assertEqual(cfg["tile_warps"], 4)
        self.assertEqual(cfg["tile_stages"], 2)
        self.assertEqual(cfg["sel_mode"], "mass")
        self.assertEqual(cfg["sel_peak_weight"], 4.0)
        self.assertTrue(cfg["tile3d"])
        self.assertTrue(cfg["fp8_pv"])
        self.assertTrue(cfg["stats_quant"])
        self.assertEqual(cfg["stats_bt"], 32)
        self.assertEqual(cfg["stats_bl"], 2)
        cfg_fast = fp8_leaf.resolve_live_fp8_leaf_settings("fast")
        self.assertEqual(cfg_fast["exact_keys"], 4096)
        live_src = (ROOT / "h3" / "htrc_flat_live_backend.py").read_text(encoding="utf-8")
        self.assertIn('APL_HTRC_FLAT_DISPATCH","eager"', live_src)
        self.assertIn('choice == "fp8_leaf"', live_src)


if __name__ == "__main__":
    unittest.main()
