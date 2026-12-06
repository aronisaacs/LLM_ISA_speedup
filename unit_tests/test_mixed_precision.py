"""Plain int4 (q4_0) fake quantization against a line-by-line copy of ggml's quantize_row_q4_0_ref. No model load."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from catalog.compressions import mixed_precision
from compression_topics.mixed_precision.algorithms.mixed_precision import apply
from compression_topics.mixed_precision.scripts.int4_first import run
from engine.kv_compress.methods import validate_options


def _ggml_q4_0_roundtrip(row: np.ndarray) -> np.ndarray:
    """quantize_row_q4_0_ref then dequantize_row_q4_0 (ggml-quants.c), in float32 scalars."""
    out = np.empty_like(row, dtype=np.float32)
    for start in range(0, row.size, 32):
        block = row[start:start + 32].astype(np.float32)
        amax, vmax = np.float32(0), np.float32(0)
        for v in block:
            if amax < abs(v):
                amax, vmax = abs(v), v
        d = np.float32(vmax / np.float32(-8))
        inv = np.float32(1) / d if d else np.float32(0)
        d16 = np.float32(np.float16(d))
        for j, v in enumerate(block):
            x = np.float32(v * inv)
            code = min(15, int(np.float32(x + np.float32(8.5))))
            out[start + j] = np.float32((code - 8) * d16)
    return out


class Int4Tests(unittest.TestCase):
    def test_matches_ggml_reference(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 5, 128) * torch.logspace(-3, 1, 128)  # varied block ranges
        x[0, 0, 0, :32] = 0  # all-zero block: d = 0, codes 8, reads back 0
        x[0, 0, 1, 3], x[0, 0, 1, 7] = 2.0, -2.0  # tie in magnitude: the first (+2) sets d's sign
        got = apply(x, layer_idx=0, target="k").numpy()
        want = np.stack([_ggml_q4_0_roundtrip(r) for r in x.reshape(-1, 128).numpy()]).reshape(x.shape)
        np.testing.assert_array_equal(got, want)

    def test_keeps_dtype_and_error_is_small(self):
        x = torch.randn(1, 8, 16, 128, dtype=torch.bfloat16)
        y = apply(x, layer_idx=0, target="v")
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertLess(((y.float() - x.float()).norm() / x.float().norm()).item(), 0.15)

    def test_three_and_two_bits(self):
        torch.manual_seed(1)
        x = torch.randn(4, 128)
        for bits, levels in ((3, range(-4, 4)), (2, range(-2, 2))):
            y = apply(x, layer_idx=0, target="v", bits=bits).reshape(4, 4, 32)
            blocks = x.reshape(4, 4, 32)
            first = blocks.abs().argmax(-1, keepdim=True)
            d = (blocks.gather(-1, first) / -(1 << (bits - 1))).half().float()
            codes = y / d
            self.assertTrue(torch.allclose(codes, codes.round(), atol=1e-4))
            self.assertTrue(set(codes.round().int().unique().tolist()) <= set(levels))
        errors = [((apply(x, layer_idx=0, target="v", bits=b) - x).norm() / x.norm()).item() for b in (4, 3, 2)]
        self.assertLess(errors[0], errors[1])
        self.assertLess(errors[1], errors[2])

    def test_options(self):
        validate_options("mixed_precision", {"bits": 4})
        validate_options("mixed_precision", {"bits": 2})
        with self.assertRaises(ValueError):
            validate_options("mixed_precision", {"bits": 1})
        with self.assertRaises(ValueError):
            validate_options("mixed_precision", {"outliers": 4})
        with self.assertRaises(ValueError):
            validate_options("mixed_precision", {"window": 32})
        self.assertEqual(mixed_precision()["pipeline"][0]["bits"], 4)

    def test_run_pairs_dense_and_int4_on_the_same_subset(self):
        configurations = run(400)["configurations"]
        self.assertEqual(len(configurations), 12)
        tags = [c["name"].rsplit("_", 1)[1] for c in configurations]
        self.assertEqual(set(tags[:6]), {"dense", "int4"})  # dense and int4 before any int3 / int2
        self.assertEqual(set(tags[6:]), {"int3", "int2"})
        gsm8k = [c for c in configurations if c["tasks"] == ["gsm8k"]]
        self.assertEqual([c["limit"] for c in gsm8k], [400] * 4)
        self.assertTrue(all(c["log_samples"] for c in configurations))


if __name__ == "__main__":
    unittest.main()
