"""CPU-only tests of the public dispatch policy; no CUDA claims."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h3.inference import attention_bthd, backend_for_step


class StepPolicyTest(unittest.TestCase):
    def setUp(self):
        self.q = SimpleNamespace(shape=(1, 56, 259, 128))
        self.out = SimpleNamespace(shape=(1, 259, 56, 128))
        self.dense = Mock(return_value=self.out)
        self.layout = SimpleNamespace(
            seq_len=259, signature=(19, 5, 12, 16, 0),
            segments=[(0, 19, "text"), (19, 259, "video")],
        )

    def call(self, step, family="vsa", **kwargs):
        return attention_bthd(
            self.q, self.q, self.q, heads=56, checkpoint_family=family,
            step_index=step, dense_attention=self.dense, **kwargs,
        )

    def test_vsa_schedule(self):
        self.assertEqual([backend_for_step("vsa", i) for i in range(8)],
                         ["dense", "dense"] + ["htrc"] * 6)

    def test_dense_checkpoint_uses_htrc_from_step_zero(self):
        self.assertEqual(backend_for_step("dense", 0), "htrc")
        with patch("h3.inference._sparse_attention", return_value=self.out) as sparse:
            self.assertIs(self.call(0, "dense"), self.out)
            self.assertFalse(sparse.call_args.kwargs["require_3d"])
        self.dense.assert_not_called()

    def test_warmup_counts_steps_not_attention_calls(self):
        with patch("h3.inference._sparse_attention", return_value=self.out) as sparse:
            for step in (0, 1):
                for _ in range(42):
                    self.assertIs(self.call(step), self.out)
            sparse.assert_not_called()
            self.assertEqual(self.dense.call_count, 84)
            for _ in range(42):
                self.assertIs(self.call(2, layout=self.layout), self.out)
            self.assertEqual(sparse.call_count, 42)
            self.assertTrue(sparse.call_args.kwargs["require_3d"])
            self.assertIs(sparse.call_args.kwargs["layout"], self.layout)
            # A new run starts with dense again.
            self.call(0)
            self.assertEqual(self.dense.call_count, 85)
            self.assertEqual(sparse.call_count, 42)

    def test_invalid_step_or_family_fails_closed(self):
        for step in (-1, 1.5, True, None):
            with self.subTest(step=step), self.assertRaises(ValueError):
                backend_for_step("vsa", step)
        with self.assertRaises(ValueError):
            backend_for_step("unknown", 0)

    def test_missing_or_invalid_video_layout_rejected_after_warmup(self):
        bad = [
            None,
            SimpleNamespace(seq_len=258, signature=self.layout.signature,
                            segments=self.layout.segments),
            SimpleNamespace(seq_len=259, signature=self.layout.signature,
                            segments=[(0, 19, "text"), (20, 259, "video")]),
            SimpleNamespace(seq_len=259, signature=(19, 4, 12, 16, 0),
                            segments=self.layout.segments),
        ]
        with patch("h3.inference._sparse_attention") as sparse:
            for layout in bad:
                with self.subTest(layout=layout), self.assertRaises(ValueError):
                    self.call(2, layout=layout)
            sparse.assert_not_called()

    def test_masks_and_wrong_output_rejected(self):
        with self.assertRaises(ValueError):
            self.call(0, mask=object())
        self.dense.return_value = self.q
        with self.assertRaises(ValueError):
            self.call(0)


if __name__ == "__main__":
    unittest.main()
