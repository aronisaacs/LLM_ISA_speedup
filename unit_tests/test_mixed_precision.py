"""int4 + 1 int8 outlier per block (the reported mixed-precision format) against a scalar version of its description. No model load."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import torch

from catalog.compressions import DENSE, mixed_precision
from compression_topics.mixed_precision.algorithms.mixed_precision import (
    BITS_PER_VALUE, BITS_PER_VALUE_STORED, apply, outlier_clip_rate)
from compression_topics.mixed_precision.scripts.report import RESULTS, run
from engine.eval_runner.cache import simulation_identity
from engine.kv_compress import parse_kv_spec
from engine.kv_compress.methods import validate_options

ROOT = Path(__file__).resolve().parents[1]


def _outlier_block(block: np.ndarray) -> np.ndarray:
    """One block, written out scalar by scalar from the format's description (q4_0 arithmetic for the rest)."""
    block = block.astype(np.float32)
    j = min(range(32), key=lambda i: (-abs(block[i]), i))  # largest |x|, first index on ties
    rest = block.copy()
    rest[j] = 0
    amax, vmax = np.float32(0), np.float32(0)
    for v in rest:  # quantize_row_q4_0_ref's loop: strict <, so the first of equal magnitudes wins
        if amax < abs(v):
            amax, vmax = abs(v), v
    d = np.float32(vmax / np.float32(-8))
    need = np.float32(abs(block[j]) / np.float32(127))
    if abs(d) < need:
        d = need if d >= 0 else -need
    inv = np.float32(1) / d if d else np.float32(0)
    d16 = np.float32(np.float16(d))
    out = np.empty(32, dtype=np.float32)
    for i, v in enumerate(rest):
        code = min(15, int(np.float32(np.float32(v * inv) + np.float32(8.5))))
        out[i] = np.float32((code - 8) * d16)
    o = max(-127, min(127, int(np.floor(block[j] / d16 + np.float32(0.5))))) if d16 else 0
    out[j] = np.float32(o * d16)
    return out


class FormatTests(unittest.TestCase):
    def test_matches_the_scalar_description(self):
        torch.manual_seed(2)
        x = torch.randn(3, 4, 128) * torch.logspace(-3, 1, 128)  # varied block ranges
        x[0, 0, 5] = 40.0  # one large outlier
        x[1, 0, 70] = 1e4  # far above 16x the rest: the scale grows so int8 holds it
        x[0, 1, 32:64] = 0
        x[0, 1, 40] = 3.0  # rest all zero: d from the outlier
        x[0, 2, :32] = 0  # all-zero block: reads back 0
        x[0, 3, 3], x[0, 3, 7], x[0, 3, 9] = 2.0, -2.0, 1.5  # tie: index 3 is the outlier, -2 sets d's sign
        got = apply(x, layer_idx=0, target="k").numpy()
        want = np.stack([_outlier_block(b) for b in x.reshape(-1, 32).numpy()]).reshape(x.shape)
        np.testing.assert_array_equal(got, want)

    def test_keeps_dtype_and_error_is_small(self):
        x = torch.randn(1, 8, 16, 128, dtype=torch.bfloat16)
        y = apply(x, layer_idx=0, target="v")
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertLess(((y.float() - x.float()).norm() / x.float().norm()).item(), 0.12)

    def test_outlier_never_clips(self):
        spiky = torch.randn(256, 128)
        spiky[:, 7] = 1e3  # 1000x the rest in every first block
        self.assertEqual(outlier_clip_rate(spiky), 0.0)
        y = apply(spiky, layer_idx=0, target="k")
        self.assertLess((y[:, 7] - spiky[:, 7]).abs().max().item() / 1e3, 0.005)

    def test_bits_per_value(self):
        self.assertAlmostEqual(BITS_PER_VALUE, 4.90625)
        self.assertEqual(BITS_PER_VALUE_STORED, 5.0)

    def test_only_the_reported_format(self):
        validate_options("mixed_precision", {"bits": 4, "block_outliers": 1})
        for bad in ({"bits": 3}, {"block_outliers": 0}, {"block_outliers": 2}, {"window": 32}):
            with self.assertRaises(ValueError):
                validate_options("mixed_precision", {"bits": 4, "block_outliers": 1, **bad})
        self.assertEqual(mixed_precision()["pipeline"][0], {"method": "mixed_precision", "k_layers": "all",
                                                            "v_layers": "all", "bits": 4, "block_outliers": 1})


class ReportRunTests(unittest.TestCase):
    def test_dense_and_int4_o1_on_every_model_task(self):
        configurations = run()["configurations"]
        self.assertEqual(len(configurations), 14)
        self.assertEqual([c["kv"] for c in configurations], [DENSE, mixed_precision()] * 7)
        self.assertTrue(all(c["log_samples"] and "limit" not in c for c in configurations))  # full sets
        tasks = {(c["model_args"].split(",")[0], c["tasks"][0]) for c in configurations}
        self.assertEqual(len(tasks), 7)

    def test_recorded_rows_keep_their_identity(self):
        """Every reported run's identity matches a row in the committed results.json (nothing reruns)."""
        recorded = json.loads((ROOT / RESULTS / "results.json").read_text())
        rows = [json.dumps(row["identity"], sort_keys=True) for rows in recorded.values() for row in rows]
        base, configurations = (lambda r: ({k: v for k, v in r.items() if k != "configurations"},
                                           r["configurations"]))(run())
        for configuration in configurations:
            identity = simulation_identity(base, configuration, parse_kv_spec(configuration["kv"]))
            self.assertIn(json.dumps(identity, sort_keys=True), rows, configuration["name"])


if __name__ == "__main__":
    unittest.main()
