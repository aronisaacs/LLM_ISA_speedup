#!/usr/bin/env python3
"""Mixed-precision accuracy for reporting: dense vs int4 + 1 int8 per block, every contract model and task.

The format (``mixed_precision`` bits=4, block_outliers=1; 4.91 bits per value, 5.0 as the kernel
stores it): llama.cpp's q4_0 block of 32 features per token and KV head, with the block's largest value
stored apart as an int8 code on the block scale plus its 5-bit position. Every layer's K and V. No
calibration, no exact window, no exact prompt attention (Aron, 2026-12-07): every layer gets the same
format, each block's outlier is chosen when its token is written, and every token, prompt included, is
stored and attended to quantized. The query stays at full precision. Plain int4 and a second outlier
per block are not reported (Aron, 2026-12-07).

``int4_o1_q8`` (Aron, 2026-12-10): the same format with every attention layer's post-RoPE query also
rounded to int8 per 32 features (F32 scale), as the DQ4ODOT kernel reads it. Added to the same study, so
the dense and int4 + 1 rows of job 3149 are reused (``--skip-existing``) and only these 7 runs are new.

Models and tasks as the vector / spatial reruns (``kl_greedy/scripts/rerun.py``), full datasets:
Llama 3.1 8B-Instruct and Qwen3.5-9B (thinking off; only its 8 full-attention layers have a KV cache)
on GSM8K, HumanEval-instruct and C-Eval 5-shot; CodeLlama 7B (base) on HumanEval with its body-indent
prompt. Every run logs per-question scores, so int4 + 1 is compared with dense on the same questions.

Run order (each GPU takes every Nth run): the slowest model-tasks first. The study has its own
results.json, so dense runs here too rather than reusing other studies' rows.

  python compression_topics/mixed_precision/scripts/report.py              # run (resumes)
  python compression_topics/mixed_precision/scripts/report.py --summary    # paired table
  python compression_topics/mixed_precision/scripts/report.py --dry-run    # run list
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
from catalog.models import BATCH_SIZE, CODELLAMA_7B, LLAMA31_8B, QWEN35_9B  # noqa: E402
from catalog.tasks import CEVAL_VALID_5SHOT, GSM8K_20PCT, HUMANEVAL_CODELLAMA, HUMANEVAL_INSTRUCT  # noqa: E402
from compression_topics.mixed_precision.algorithms.mixed_precision import BITS_PER_VALUE, BITS_PER_VALUE_STORED  # noqa: E402

RESULTS = "compression_topics/mixed_precision/figures/report"
METRICS = {"gsm8k": "exact_match,flexible-extract", "humaneval_instruct": "pass@1,create_test",
           "humaneval_codellama": "pass@1,create_test", "ceval-valid": "acc,none"}
KVS = (("dense", DENSE), ("int4_o1", mixed_precision()), ("int4_o1_q8", mixed_precision(query_int8=True)))
# Paired comparisons in --summary: (baseline tag, compared tag).
PAIRS = (("dense", "int4_o1"), ("dense", "int4_o1_q8"), ("int4_o1", "int4_o1_q8"))
MODELS = {"llama": LLAMA31_8B, "qwen": QWEN35_9B, "codellama": CODELLAMA_7B}
GSM8K = {**GSM8K_20PCT, "file": "gsm8k"}  # the full test set (GSM8K_20PCT's name is historical)
# Slowest first, arranged so that each of 4 GPUs gets one long GSM8K run and a similar total.
ORDER = (("qwen", GSM8K), ("llama", GSM8K), ("llama", HUMANEVAL_INSTRUCT),
         ("codellama", HUMANEVAL_CODELLAMA), ("qwen", CEVAL_VALID_5SHOT), ("qwen", HUMANEVAL_INSTRUCT),
         ("llama", CEVAL_VALID_5SHOT))


def run() -> dict:
    configurations = []
    for model, task in ORDER:
        extra = {key: value for key, value in task.items() if key not in {"name_task", "file"}}
        for tag, kv in KVS:
            configurations.append({
                "name": f"{model}_{task['name_task']}_mp_{tag}",
                "model_args": MODELS[model],
                "kv": kv,
                "output_path": f"{RESULTS}/{model}_{task['file']}_{tag}.json",
                "log_samples": True,
                **extra,
            })
    return {"model": "hf", "batch_size": BATCH_SIZE, "configurations": configurations}


def _scores(path: Path, metric: str) -> dict:
    """(task, doc_id) -> score from a samples log (one JSON line per task, question and filter)."""
    name, filt = metric.split(",")
    out = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["filter"] == filt and name in row["metrics"]:
            out[(row["task"], row["doc_id"])] = float(row["metrics"][name])
    return out


def summary() -> None:
    """Per model-task and pair (PAIRS): both scores, the paired difference (± one standard error) and how
    many questions only one side got right."""
    folder = ROOT / RESULTS
    print(f"int4 + 1 int8 per block: {BITS_PER_VALUE:.2f} bits per value ({BITS_PER_VALUE_STORED:.1f} as stored), dense 16;"
          " int4_o1_q8 also rounds the query to int8")
    for model, task in sorted(ORDER, key=lambda item: list(MODELS).index(item[0])):
        metric = METRICS[task["tasks"][0]]
        logs = {tag: folder / f"{model}_{task['file']}_{tag}.samples.jsonl" for tag, _ in KVS}
        for base, other in PAIRS:
            label = f"{model:9s} {task['name_task']:18s} {other} vs {base}"
            missing = [tag for tag in (base, other) if not logs[tag].exists()]
            if missing:
                print(f"{label}: not finished: {', '.join(missing)}")
                continue
            a, b = _scores(logs[base], metric), _scores(logs[other], metric)
            common = sorted(set(a) & set(b))
            n = len(common)
            diffs = [b[k] - a[k] for k in common]
            mean = sum(diffs) / n
            se = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1) / n) if n > 1 else float("nan")
            print(f"{label}: n={n:5d}  {base} {sum(a[k] for k in common) / n:.3f}  {other} {sum(b[k] for k in common) / n:.3f}"
                  f"  diff {100 * mean:+.1f} ± {100 * se:.1f} pts   only {base} right {sum(x < 0 for x in diffs)},"
                  f" only {other} right {sum(x > 0 for x in diffs)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the run list and each GPU's share, then stop")
    parser.add_argument("--gpus", type=int, default=4, help="--dry-run only: GPUs to split the list over")
    args = parser.parse_args()
    if args.summary:
        summary()
        return
    if args.dry_run:
        configurations = run()["configurations"]
        for gpu in range(args.gpus):
            print(f"gpu{gpu}: " + ", ".join(c["name"] for c in configurations[gpu::args.gpus]))
        return
    from engine.eval_runner.progress import mirror_terminal

    folder = ROOT / RESULTS
    folder.mkdir(parents=True, exist_ok=True)
    mirror_terminal(folder)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(run(), handle)
        path = Path(handle.name)
    try:
        subprocess.run([sys.executable, str(ROOT / "engine" / "multi_run.py"), "--run", str(path), "--skip-existing",
                        "--results-root", str(folder)], cwd=ROOT, check=True)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
