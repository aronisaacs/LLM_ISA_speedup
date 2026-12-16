"""pytorch_spatial: levels 25/40/47, sequential (joint) climb with a fake scorer, the task run it becomes."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from compression_topics.kl_greedy.scripts import rerun
from compression_topics.spatial.scripts import pytorch_spatial as ps
from engine.kv_compress.spec import parse_kv_spec

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("wikitext", "arc_5shot", "gsm8k", "mbpp")
COST = {25: 1.0, 30: 1.6, 40: 3.0, 47: 7.0}


def fake_score(candidates):
    """Separable fake KL: keys of late layers cost more; domains on different scales."""
    out = {}
    for key, assignment in candidates.items():
        total = sum((1 + s.layer % 7) * (2.5 if s.target == "k" else 1) * COST[lvl] for s, lvl in assignment.items())
        out[key] = {d: total * (i + 1) + 1e-9 for i, d in enumerate(DOMAINS)}
    return out


class PytorchSpatialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=ROOT / "compression_topics" / "spatial"))
        self.old = ps.OUT
        ps.OUT = self.tmp.relative_to(ROOT)
        self.args = SimpleNamespace(timing=None, lazy_top=ps.LAZY_TOP, full_every=ps.FULL_EVERY)

    def tearDown(self):
        ps.OUT = self.old
        shutil.rmtree(self.tmp)

    def test_levels_and_net_savings(self):
        self.assertEqual(ps.LEVELS, (25, 40, 47))
        for name, dim_saving in (("llama", (0.2495, 0.3995, 0.4695)), ("qwen", (0.2498, 0.3998, 0.4698))):
            got = [r.fraction for r in ps.rungs(name)]
            for g, want in zip(got, dim_saving):
                self.assertAlmostEqual(g, want, places=4)
        self.assertLess(max(ps.BUDGETS), ps.rungs("llama")[-1].fraction)

    def test_rerun_out_dir_points_here_only_inside_our_folders(self):
        before = rerun.out_dir(self.args, "llama", "spatial")
        with ps.our_folders():
            self.assertEqual(rerun.out_dir(self.args, "llama", "spatial"), ROOT / ps.OUT / "llama")
        self.assertEqual(rerun.out_dir(self.args, "llama", "spatial"), before)

    def test_search_writes_nested_maps_the_task_stage_reads(self):
        for name in ("qwen", "llama"):
            chosen = ps.search(self.args, name, score=fake_score)
            self.assertEqual([s["tag"] for s in chosen], ["p10", "p20", "p30", "p35", "p40", "p45"])
            previous = {}
            for s in chosen:
                self.assertGreaterEqual(s["compression"], s["budget"] - 1e-12)
                self.assertEqual(s["calibration"]["allocator"], "joint_kl")
                levels = {(a["layer"], a["target"]): a["level"] for a in s["assignment"]}
                self.assertTrue(set(levels.values()) <= set(ps.LEVELS))
                self.assertTrue(all(levels.get(k, 0) >= v for k, v in previous.items()))  # nested climb
                previous = levels
                parse_kv_spec(s["kv"])
                layers = {layer for step in s["kv"]["pipeline"] for layer in step["k_layers"] + step["v_layers"]}
                self.assertTrue(layers <= set(rerun.MODELS[name].kv_layers))
                self.assertEqual({step["window"] for step in s["kv"]["pipeline"]}, {32})
            with ps.our_folders():
                run = rerun.tasks_run(self.args, name, "spatial")
            n_tasks = len(rerun.MODELS[name].tasks)
            self.assertEqual(len(run["configurations"]), n_tasks * 7)  # dense + 6 budgets
            self.assertTrue(all(c["output_path"].startswith(str(ps.OUT / name)) for c in run["configurations"]))
            saved = json.loads((ROOT / ps.OUT / name / "selections.json").read_text())
            self.assertEqual(len(saved), 6)

    def test_search_resumes_without_rescoring(self):
        ps.search(self.args, "qwen", score=fake_score)
        calls = []
        ps.search(self.args, "qwen", score=lambda c: calls.append(c) or fake_score(c))
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
