#!/usr/bin/env python3
"""Does plain int4 on every layer hurt Llama 3.1 8B-Instruct on the contract tasks? Quick check.

Dense and int4 (llama.cpp's q4_0 block on every layer's K and V, every token, no exact window;
4.5 bits per value), then int3 and int2 (the same block with 3- / 2-bit codes; 3.5 / 2.5 bits per
value) on C-Eval 5-shot, GSM8K and HumanEval-instruct. Dense and int4 come first in the run list
(each GPU walks every Nth run in order), so their rows finish before any int3 / int2 run starts on
that GPU; ``--summary`` shows whatever has finished. For turnaround, GSM8K runs its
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
KVS = (("dense", DENSE), ("int4", mixed_precision(bits=4)), ("int3", mixed_precision(bits=3)),
       ("int2", mixed_precision(bits=2)))
FIRST = ("dense", "int4")  # every task's dense and int4 run before any int3 / int2 run


def tasks(gsm8k_limit: int) -> list[dict]:
    gsm8k = {**GSM8K_20PCT, "file": f"gsm8k_first{gsm8k_limit}", "limit": gsm8k_limit}
    return [gsm8k, HUMANEVAL_INSTRUCT, CEVAL_VALID_5SHOT]  # slowest first


def run(gsm8k_limit: int) -> dict:
    configurations = []
    phases = ([kv for kv in KVS if kv[0] in FIRST], [kv for kv in KVS if kv[0] not in FIRST])
    for phase in phases:
        for task in tasks(gsm8k_limit):
            extra = {key: value for key, value in task.items() if key not in {"name_task", "file"}}
            for tag, kv in phase:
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


def summary(gsm8k_limit: int, folder: Path | None = None, kvs=KVS) -> None:
    """Per task: dense score, then each finished variant's paired difference from dense on the same
    questions, its standard error, and how many questions only dense / only the variant got right."""
    folder = ROOT / RESULTS if folder is None else folder
    for task in tasks(gsm8k_limit):
        metric = METRICS[task["tasks"][0]]
        logs = {tag: folder / f"{task['file']}_{tag}.samples.jsonl" for tag, _ in kvs}
        if not logs["dense"].exists():
            print(f"{task['name_task']}: dense not finished")
            continue
        dense = _scores(logs["dense"], metric)
        print(f"{task['name_task']}  ({len(dense)} questions, {metric})  dense {sum(dense.values()) / len(dense):.3f}")
        for tag, _ in kvs[1:]:
            if not logs[tag].exists():
                print(f"  {tag}: not finished")
                continue
            other = _scores(logs[tag], metric)
            common = sorted(set(dense) & set(other))
            n = len(common)
            diffs = [other[k] - dense[k] for k in common]
            mean = sum(diffs) / n
            se = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1) / n) if n > 1 else float("nan")
            score = sum(other[k] for k in common) / n
            print(f"  {tag}: {score:.3f}  diff {mean:+.3f} ± {se:.3f}   only dense right {sum(x < 0 for x in diffs)},"
                  f" only {tag} right {sum(x > 0 for x in diffs)}")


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
