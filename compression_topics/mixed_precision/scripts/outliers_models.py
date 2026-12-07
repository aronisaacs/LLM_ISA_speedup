#!/usr/bin/env python3
"""int4 + int8 outliers per block on Qwen3.5-9B and CodeLlama 7B (outliers_first.py's study on the other two models).

Variants: dense, int4 + 1 int8 per block (4.91 bits; the format the gem5 kernel uses), plain int4
(4.50) and int4 + 2 int8 (5.31), on every layer's K and V, every token, no exact window. Plain int4
shows whether the model loses anything without outliers; + 2 shows whether a second outlier (which
would change the gem5 metadata layout) helps (Aron, 2026-12-07). The query stays at full precision.

No calibration, no exact window, no exact prompt attention (Aron, 2026-12-07): every layer gets the same
format, each block's outliers are chosen when its token is written, and every token, prompt included,
is stored and attended to quantized.

Tasks as the vector / spatial reruns (``kl_greedy/scripts/rerun.py``): Qwen3.5-9B (thinking off; only
its 8 full-attention layers have a KV cache, so only those are quantized) on GSM8K (first 400), C-Eval
5-shot and HumanEval-instruct; CodeLlama 7B (base) on HumanEval with its body-indent prompt. Every run
logs per-question scores, so each variant is compared with dense on the same questions.

Run order (each GPU takes every Nth run): dense and int4 + 1 of every model-task first, slowest
first, so the main answer is in before plain int4 and + 2 start. The study has its own results.json.

  python compression_topics/mixed_precision/scripts/outliers_models.py              # run (resumes)
  python compression_topics/mixed_precision/scripts/outliers_models.py --summary    # paired tables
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
from catalog.models import BATCH_SIZE, CODELLAMA_7B, QWEN35_9B  # noqa: E402
from catalog.tasks import CEVAL_VALID_5SHOT, GSM8K_20PCT, HUMANEVAL_CODELLAMA, HUMANEVAL_INSTRUCT  # noqa: E402
from compression_topics.mixed_precision.algorithms.mixed_precision import bits_per_value  # noqa: E402
from compression_topics.mixed_precision.scripts.int4_first import _scores  # noqa: E402

RESULTS = "compression_topics/mixed_precision/figures/outliers_models"
METRICS = {"gsm8k": "exact_match,flexible-extract", "humaneval_instruct": "pass@1,create_test",
           "humaneval_codellama": "pass@1,create_test", "ceval-valid": "acc,none"}
LEVELS = ((4, 1), (4, 0), (4, 2))  # (bits, int8 outliers per block); + 1 first
KVS = (("dense", DENSE),
       *((f"int{b}_o{k}", mixed_precision(bits=b, block_outliers=k)) for b, k in LEVELS))
FIRST = ("dense", "int4_o1")


def model_tasks(gsm8k_limit: int) -> list[tuple[str, str, dict]]:
    """(model tag, model_args, task), slowest first."""
    gsm8k = {**GSM8K_20PCT, "file": f"gsm8k_first{gsm8k_limit}", "limit": gsm8k_limit}
    return [("qwen", QWEN35_9B, gsm8k), ("qwen", QWEN35_9B, HUMANEVAL_INSTRUCT),
            ("codellama", CODELLAMA_7B, HUMANEVAL_CODELLAMA), ("qwen", QWEN35_9B, CEVAL_VALID_5SHOT)]


def run(gsm8k_limit: int) -> dict:
    configurations = []
    phases = ([kv for kv in KVS if kv[0] in FIRST], [kv for kv in KVS if kv[0] not in FIRST])
    for phase in phases:
        for model, model_args, task in model_tasks(gsm8k_limit):
            extra = {key: value for key, value in task.items() if key not in {"name_task", "file"}}
            for tag, kv in phase:
                configurations.append({
                    "name": f"{model}_{task['name_task']}_mpo_{tag}",
                    "model_args": model_args,
                    "kv": kv,
                    "output_path": f"{RESULTS}/{model}_{task['file']}_{tag}.json",
                    "log_samples": True,
                    **extra,
                })
    return {"model": "hf", "batch_size": BATCH_SIZE, "configurations": configurations}


def summary(gsm8k_limit: int) -> None:
    """Per model-task: dense, then each finished variant's score and paired difference from dense (± one
    standard error), and how many questions only dense / only the variant got right."""
    folder = ROOT / RESULTS
    print("bits per value: " + ", ".join(f"int{b}_o{k} {bits_per_value(b, k):.2f}" for b, k in sorted(LEVELS))
          + " (dense 16)")
    for model, _, task in model_tasks(gsm8k_limit):
        metric = METRICS[task["tasks"][0]]
        logs = {tag: folder / f"{model}_{task['file']}_{tag}.samples.jsonl" for tag, _ in KVS}
        if not logs["dense"].exists():
            print(f"{model} {task['name_task']}: dense not finished")
            continue
        dense = _scores(logs["dense"], metric)
        print(f"{model} {task['name_task']}  ({len(dense)} questions, {metric})  dense {sum(dense.values()) / len(dense):.3f}")
        for tag, _ in KVS[1:]:
            if not logs[tag].exists():
                print(f"  {tag}: not finished")
                continue
            other = _scores(logs[tag], metric)
            common = sorted(set(dense) & set(other))
            n = len(common)
            diffs = [other[k] - dense[k] for k in common]
            mean = sum(diffs) / n
            se = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1) / n) if n > 1 else float("nan")
            print(f"  {tag}: {sum(other[k] for k in common) / n:.3f}  diff {mean:+.3f} ± {se:.3f}"
                  f"   only dense right {sum(x < 0 for x in diffs)}, only {tag} right {sum(x > 0 for x in diffs)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gsm8k-limit", type=int, default=400)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the run list and stop")
    args = parser.parse_args()
    if args.summary:
        summary(args.gsm8k_limit)
        return
    if args.dry_run:
        for index, configuration in enumerate(run(args.gsm8k_limit)["configurations"]):
            print(f"{index:2d}  {configuration['name']}")
        return
    from engine.eval_runner.progress import mirror_terminal

    folder = ROOT / RESULTS
    folder.mkdir(parents=True, exist_ok=True)
    mirror_terminal(folder)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(run(args.gsm8k_limit), handle)
        path = Path(handle.name)
    try:
        subprocess.run([sys.executable, str(ROOT / "engine" / "multi_run.py"), "--run", str(path), "--skip-existing",
                        "--results-root", str(folder)], cwd=ROOT, check=True)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
