"""pytorch_spatial: levels 25/40/47, isolated greedy on kl_greedy's per-slot KL scores, the task run it becomes."""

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


class PytorchSpatialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=ROOT / "compression_topics" / "spatial"))
        self.old = ps.OUT
        ps.OUT = self.tmp.relative_to(ROOT)
        self.args = SimpleNamespace(timing=None)

    def tearDown(self):
        ps.OUT = self.old
        shutil.rmtree(self.tmp)

    def test_method_is_rerun_spatial_with_three_levels(self):
        spec, base = rerun.METHODS[ps.METHOD], rerun.METHODS["spatial"]
        self.assertEqual(spec.levels, (25, 40, 47))
        self.assertEqual(spec.uniform, 0)  # no all-PR0 map
        self.assertEqual(spec.budgets, base.budgets)
        self.assertEqual((spec.reference, spec.batch_size, spec.loglikelihood_batch_size),
                         (base.reference, base.batch_size, base.loglikelihood_batch_size))

    def test_rerun_out_dir_points_here_only_inside_our_folders(self):
        before = rerun.out_dir(self.args, "llama", ps.METHOD)
        with ps.our_folders():
            self.assertEqual(rerun.out_dir(self.args, "llama", ps.METHOD), ROOT / ps.OUT / "llama")
        self.assertEqual(rerun.out_dir(self.args, "llama", ps.METHOD), before)

    def test_greedy_maps_and_their_task_run(self):
        for name in ("qwen", "codellama", "llama"):
            chosen = ps.greedy(name)
            self.assertEqual([s["tag"] for s in chosen], ["p10", "p20", "p30", "p35", "p40", "p45"])
            previous = {}
            for s in chosen:
                self.assertGreaterEqual(s["compression"], s["budget"] - 1e-9)
                self.assertEqual(s["calibration"]["allocator"], "greedy_isolated_kl")
                levels = {(a["layer"], a["target"]): a["level"] for a in s["assignment"]}
                self.assertTrue(set(levels.values()) <= set(ps.LEVELS))
                self.assertTrue(all(levels.get(k, 0) >= v for k, v in previous.items()))  # budgets nest
                previous = levels
                parse_kv_spec(s["kv"])
                self.assertEqual({step["window"] for step in s["kv"]["pipeline"]}, {32})
                self.assertEqual(s["kv"], s["calibration_kv"])  # spatial: tasks run what the KL scored
            with ps.our_folders():
                run = rerun.tasks_run(self.args, name, ps.METHOD)
            self.assertEqual(len(run["configurations"]), len(rerun.MODELS[name].tasks) * 7)  # dense + 6 budgets
            saved = json.loads((ROOT / ps.OUT / name / "selections.json").read_text())
            self.assertEqual(len(saved), 6)

    def test_an_unchanged_map_keeps_its_kv(self):
        # Llama p40 picks no 10 or 49 % slot in the 10..49 % run, so its map and kv are unchanged: its task rows are reused.
        new = {s["tag"]: s for s in ps.greedy("llama", write=False)}["p40"]["kv"]
        old = json.loads((ROOT / ps.SINGLES / "llama" / "spatial" / "selected_p40.json").read_text())["kv"]
        self.assertEqual(new, old)


if __name__ == "__main__":
    unittest.main()
