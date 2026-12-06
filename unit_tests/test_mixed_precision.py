"""Plain int4 (q4_0) fake quantization against a line-by-line copy of ggml's quantize_row_q4_0_ref. No model load."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from catalog.compressions import mixed_precision
from compression_topics.mixed_precision.algorithms.mixed_precision import apply, bits_per_value, outlier_clip_rate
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


def _outlier_block(block: np.ndarray, bits: int, k: int) -> np.ndarray:
    """One block with k int8 outliers, written out scalar by scalar from the format's description."""
    n = 1 << (bits - 1)
    block = block.astype(np.float32)
    order = sorted(range(32), key=lambda j: (-abs(block[j]), j))  # largest first, first index on ties
    slots = order[:k]
    rest = block.copy()
    rest[slots] = 0
    amax, vmax = np.float32(0), np.float32(0)
    for v in rest:
        if amax < abs(v):
            amax, vmax = abs(v), v
    d = np.float32(vmax / np.float32(-n))
    need = np.float32(max(abs(block[j]) for j in slots) / np.float32(127))
    if abs(d) < need:
        d = need if d >= 0 else -need
    inv = np.float32(1) / d if d else np.float32(0)
    d16 = np.float32(np.float16(d))
    out = np.empty(32, dtype=np.float32)
    for j, v in enumerate(rest):
        code = min(2 * n - 1, int(np.floor(np.float32(np.float32(v * inv) + np.float32(n + 0.5)))))
        out[j] = np.float32((code - n) * d16)
    for j in slots:
        o = max(-127, min(127, int(np.floor(block[j] / d16 + np.float32(0.5)))))
        out[j] = np.float32(o * d16)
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

    def test_block_outliers_match_the_scalar_description(self):
        torch.manual_seed(2)
        x = torch.randn(3, 2, 128) * torch.logspace(-2, 1, 128)
        x[0, 0, 5] = 40.0  # a block with one large outlier
        x[1, 0, 70] = 1e4  # an outlier far above 16x the rest: the scale grows so int8 holds it
        x[0, 1, 32:64] = 0
        x[0, 1, 40] = 3.0  # remaining values all zero: d from the outlier
        for bits in (4, 3, 2):
            for k in (1, 2):
                got = apply(x, layer_idx=0, target="k", bits=bits, block_outliers=k).numpy()
                want = np.stack([_outlier_block(b, bits, k) for b in x.reshape(-1, 32).numpy()]).reshape(x.shape)
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)

    def test_outliers_cut_error_on_heavy_tails(self):
        torch.manual_seed(3)
        x = torch.distributions.StudentT(3.0).sample((64, 128))  # heavy tails, like K's outlier channels
        for bits in (3, 2):
            errors = [((apply(x, layer_idx=0, target="k", bits=bits, block_outliers=k) - x).norm() / x.norm()).item()
                      for k in (0, 1, 2)]
            self.assertLess(errors[1], errors[0])
            self.assertLess(errors[2], errors[1])
        spiky = torch.randn(256, 128)
        spiky[:, 7] = 1e3  # 1000x the rest in every first block
        for bits in (4, 3, 2):
            self.assertEqual(outlier_clip_rate(spiky, bits, 1), 0.0)
            y = apply(spiky, layer_idx=0, target="k", bits=bits, block_outliers=1)
            self.assertLess((y[:, 7] - spiky[:, 7]).abs().max().item() / 1e3, 0.005)

    def test_bits_per_value(self):
        self.assertEqual(bits_per_value(4), 4.5)
        self.assertAlmostEqual(bits_per_value(3, 1), 3.90625)
        self.assertAlmostEqual(bits_per_value(2, 2), 3.3125)

    def test_options(self):
        validate_options("mixed_precision", {"bits": 4})
        validate_options("mixed_precision", {"bits": 2})
        with self.assertRaises(ValueError):
            validate_options("mixed_precision", {"bits": 1})
        validate_options("mixed_precision", {"bits": 3, "block_outliers": 2})
        with self.assertRaises(ValueError):
            validate_options("mixed_precision", {"block_outliers": 3})
        with self.assertRaises(ValueError):
            validate_options("mixed_precision", {"outliers": 4})
        self.assertNotIn("block_outliers", mixed_precision()["pipeline"][0])  # int4_first identities unchanged
        self.assertEqual(mixed_precision(bits=3, block_outliers=1)["pipeline"][0]["block_outliers"], 1)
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


class OutliersRunTests(unittest.TestCase):
    def test_dense_first_then_int4_variants(self):
        from compression_topics.mixed_precision.scripts.outliers_first import run as outliers_run
        configurations = outliers_run(400)["configurations"]
        self.assertEqual(len(configurations), 12)
        self.assertEqual(configurations[-1]["kv"]["pipeline"][0], {"method": "mixed_precision", "k_layers": "all",
                                                                   "v_layers": "all", "bits": 4, "block_outliers": 2})
        self.assertTrue(all(c["name"].endswith("_dense") for c in configurations[:3]))
        self.assertTrue(all(c["log_samples"] for c in configurations))
