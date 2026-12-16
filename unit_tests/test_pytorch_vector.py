"""pytorch_vector: levels 25 ... 87.5 %, sequential (joint) climb to 75 % with a fake scorer, the task run it becomes."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from compression_topics.kl_greedy.scripts import rerun
from compression_topics.vector.scripts import pytorch_vector as pv
from engine.kv_compress.spec import parse_kv_spec

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("wikitext", "arc_5shot", "gsm8k", "mbpp")
COST = {25: 1.0, 37: 1.4, 37.5: 1.5, 50: 2.2, 62.5: 3.2, 75: 4.8, 87.5: 8.0}
TAGS = ["p10", "p20", "p30", "p40", "p50", "p55", "p60", "p65", "p70", "p75"]


def fake_score(candidates):
    """Separable fake KL: keys of late layers cost more; domains on different scales."""
    out = {}
    for key, assignment in candidates.items():
        total = sum((1 + s.layer % 7) * (2.5 if s.target == "k" else 1) * COST[lvl] for s, lvl in assignment.items())
        out[key] = {d: total * (i + 1) + 1e-9 for i, d in enumerate(DOMAINS)}
    return out


def windows(kv):
    return {step.get("recent_window", 0) for step in kv["pipeline"]}


class PytorchVectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=ROOT / "compression_topics" / "vector"))
        self.old = pv.OUT
        pv.OUT = self.tmp.relative_to(ROOT)
        self.args = SimpleNamespace(timing=None, lazy_top=pv.LAZY_TOP, full_every=pv.FULL_EVERY)

    def tearDown(self):
        pv.OUT = self.old
        shutil.rmtree(self.tmp)

    def test_plain_vector_levels_and_net_savings(self):
        self.assertEqual(pv.METHOD, "vector")
        self.assertEqual(pv.LEVELS, (25, 37.5, 50, 62.5, 75, 87.5))
        for name in ("llama", "qwen", "codellama"):
            got = [r.fraction for r in pv.rungs(name)]
            for g, level in zip(got, pv.LEVELS):
                self.assertAlmostEqual(g, level / 100 - 1 / 16, places=6)  # one mask bit per 16-bit value
        self.assertEqual(max(pv.BUDGETS), 0.75)
        self.assertLess(max(pv.BUDGETS), pv.rungs("llama")[-1].fraction)

    def test_rerun_out_dir_points_here_only_inside_our_folders(self):
        before = rerun.out_dir(self.args, "llama", "vector")
        with pv.our_folders():
            self.assertEqual(rerun.out_dir(self.args, "llama", "vector"), ROOT / pv.OUT / "llama")
        self.assertEqual(rerun.out_dir(self.args, "llama", "vector"), before)

    def test_search_writes_nested_maps_the_task_stage_reads(self):
        for name in ("qwen", "llama"):
            chosen = pv.search(self.args, name, score=fake_score)
            self.assertEqual([s["tag"] for s in chosen], TAGS)
            previous = {}
            for s in chosen:
                self.assertGreaterEqual(s["compression"], s["budget"] - 1e-12)
                self.assertEqual(s["calibration"]["allocator"], "joint_kl")
                levels = {(a["layer"], a["target"]): a["level"] for a in s["assignment"]}
                self.assertTrue(set(levels.values()) <= set(pv.LEVELS))
                self.assertTrue(all(levels.get(k, 0) >= v for k, v in previous.items()))  # nested climb
                previous = levels
                parse_kv_spec(s["kv"])
                parse_kv_spec(s["calibration_kv"])
                self.assertEqual(windows(s["calibration_kv"]), {0})  # calibration: no window
                self.assertEqual(windows(s["kv"]), {rerun.VECTOR_TASK_WINDOW})  # tasks: newest 32 exact
                layers = {layer for step in s["kv"]["pipeline"] for layer in step["k_layers"] + step["v_layers"]}
                self.assertTrue(layers <= set(rerun.MODELS[name].kv_layers))
            with pv.our_folders():
                run = rerun.tasks_run(self.args, name, "vector")
            n_tasks = len(rerun.MODELS[name].tasks)
            self.assertEqual(len(run["configurations"]), n_tasks * (1 + len(TAGS)))  # dense + budgets
            self.assertTrue(all(c["output_path"].startswith(str(pv.OUT / name)) for c in run["configurations"]))
            budget_runs = [c for c in run["configurations"] if not c["name"].endswith("_dense")]
            self.assertTrue(all(windows(c["kv"]) == {rerun.VECTOR_TASK_WINDOW} for c in budget_runs))
            saved = json.loads((ROOT / pv.OUT / name / "selections.json").read_text())
            self.assertEqual(len(saved), len(TAGS))

    def test_search_resumes_without_rescoring(self):
        pv.search(self.args, "qwen", score=fake_score)
        calls = []
        pv.search(self.args, "qwen", score=lambda c: calls.append(c) or fake_score(c))
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
