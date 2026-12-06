#!/usr/bin/env python3
"""Does plain int4 on every layer hurt Llama 3.1 8B-Instruct on the contract tasks? Quick check.

Dense and int4 (llama.cpp's q4_0 block on every layer's K and V, every token, no exact window;
4.5 bits per value) on C-Eval 5-shot, GSM8K and HumanEval-instruct. For turnaround, GSM8K runs its
first ``--gsm8k-limit`` questions (lm-eval's ``limit``: the first N, the same N for both); C-Eval and
HumanEval run in full. Dense runs on the same subset, and every run logs per-question scores, so
the summary is a paired comparison (questions dense got right and int4 wrong, and the reverse).

  python compression_topics/mixed_precision/scripts/int4_first.py              # run (resumes)
  python compression_topics/mixed_precision/scripts/int4_first.py --summary    # table from the logs
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catalog.compressions import DENSE, mixed_precision  # noqa: E402
from catalog.models import BATCH_SIZE, LLAMA31_8B  # noqa: E402
from catalog.tasks import CEVAL_VALID_5SHOT, GSM8K_20PCT, HUMANEVAL_INSTRUCT  # noqa: E402

RESULTS = "compression_topics/mixed_precision/figures/int4_first"
METRICS = {"gsm8k": "exact_match,flexible-extract", "humaneval_instruct": "pass@1,create_test",
           "ceval-valid": "acc,none"}
KVS = (("dense", DENSE), ("int4", mixed_precision()))


def tasks(gsm8k_limit: int) -> list[dict]:
    gsm8k = {**GSM8K_20PCT, "file": f"gsm8k_first{gsm8k_limit}", "limit": gsm8k_limit}
    return [gsm8k, HUMANEVAL_INSTRUCT, CEVAL_VALID_5SHOT]  # slowest first


def run(gsm8k_limit: int) -> dict:
    configurations = []
    for task in tasks(gsm8k_limit):
        extra = {key: value for key, value in task.items() if key not in {"name_task", "file"}}
        for tag, kv in KVS:
            configurations.append({
                "name": f"llama31_{task['name_task']}_mp_{tag}",
                "kv": kv,
                "output_path": f"{RESULTS}/{task['file']}_{tag}.json",
                "log_samples": True,
                **extra,
            })
    return {"model": "hf", "batch_size": BATCH_SIZE, "model_args": LLAMA31_8B, "configurations": configurations}


def _scores(path: Path, metric: str) -> dict:
    """(task, doc_id) -> score from a samples log (one JSON line per task, question and filter)."""
    name, filt = metric.split(",")
    out = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["filter"] == filt and name in row["metrics"]:
            out[(row["task"], row["doc_id"])] = float(row["metrics"][name])
    return out


def summary(gsm8k_limit: int) -> None:
    folder = ROOT / RESULTS
    print(f"{'task':<20}{'n':>6}{'dense':>8}{'int4':>8}{'diff':>8}{'  dense-only / int4-only right':>32}")
    for task in tasks(gsm8k_limit):
        metric = METRICS[task["tasks"][0]]
        logs = [folder / f"{task['file']}_{tag}.samples.jsonl" for tag, _ in KVS]
        if not all(log.exists() for log in logs):
            print(f"{task['name_task']:<20} not run yet")
            continue
        dense, int4 = (_scores(log, metric) for log in logs)
        common = sorted(set(dense) & set(int4))
        n = len(common)
        a = sum(dense[k] for k in common) / n
        b = sum(int4[k] for k in common) / n
        only_dense = sum(1 for k in common if dense[k] > int4[k])
        only_int4 = sum(1 for k in common if int4[k] > dense[k])
        # paired standard error of the difference (per-question differences)
        diffs = [int4[k] - dense[k] for k in common]
        se = math.sqrt(sum((x - (b - a)) ** 2 for x in diffs) / (n - 1) / n) if n > 1 else float("nan")
        print(f"{task['name_task']:<20}{n:>6}{a:>8.3f}{b:>8.3f}{b - a:>+8.3f}  (±{se:.3f})"
              f"{only_dense:>10} / {only_int4}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gsm8k-limit", type=int, default=400)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary(args.gsm8k_limit)
        return
    from engine.eval_runner.progress import mirror_terminal

    mirror_terminal(ROOT)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(run(args.gsm8k_limit), handle)
        path = Path(handle.name)
    try:
        subprocess.run([sys.executable, str(ROOT / "engine" / "multi_run.py"), "--run", str(path), "--skip-existing"],
                       cwd=ROOT, check=True)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
