#!/usr/bin/env python3
"""Do per-block int8 outliers rescue int3 and int2? Llama 3.1 8B-Instruct, every layer's K and V.

Per 32-value block, the 1 or 2 largest values are stored apart as int8 codes on the block scale
with 5-bit positions, so the scale comes from the largest remaining value (``mixed_precision``
``block_outliers``). Variants, bits per value (plain int4 = 4.5):

  int3 + 1 outlier  3.91      int3 + 2 outliers  4.31
  int2 + 1 outlier  2.91      int2 + 2 outliers  3.31

Same tasks and subset as int4_first.py (C-Eval 5-shot and HumanEval-instruct in full, the first 400
GSM8K questions), and dense again with per-question logs, so every comparison is paired. The study
has its own results.json (``--results-root`` = its folder): the dense rows repeat recorded runs.

  python compression_topics/mixed_precision/scripts/outliers_first.py              # run (resumes)
  python compression_topics/mixed_precision/scripts/outliers_first.py --summary    # paired table
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catalog.compressions import DENSE, mixed_precision  # noqa: E402
from catalog.models import BATCH_SIZE, LLAMA31_8B  # noqa: E402
from compression_topics.mixed_precision.algorithms.mixed_precision import bits_per_value  # noqa: E402
from compression_topics.mixed_precision.scripts.int4_first import summary as paired_summary, tasks  # noqa: E402

RESULTS = "compression_topics/mixed_precision/figures/outliers_first"
LEVELS = ((3, 1), (3, 2), (2, 1), (2, 2))  # (bits, outliers per block)
KVS = (("dense", DENSE),
       *((f"int{b}_o{k}", mixed_precision(bits=b, block_outliers=k)) for b, k in LEVELS))


def run(gsm8k_limit: int) -> dict:
    """Dense first, then each variant on every task (each GPU walks every Nth run in order)."""
    configurations = []
    for tag, kv in KVS:
        for task in tasks(gsm8k_limit):
            extra = {key: value for key, value in task.items() if key not in {"name_task", "file"}}
            configurations.append({
                "name": f"llama31_{task['name_task']}_mpo_{tag}",
                "kv": kv,
                "output_path": f"{RESULTS}/{task['file']}_{tag}.json",
                "log_samples": True,
                **extra,
            })
    return {"model": "hf", "batch_size": BATCH_SIZE, "model_args": LLAMA31_8B, "configurations": configurations}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gsm8k-limit", type=int, default=400)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    folder = ROOT / RESULTS
    if args.summary:
        print("bits per value: " + ", ".join(f"int{b}_o{k} {bits_per_value(b, k):.2f}" for b, k in LEVELS)
              + " (plain int4 4.50)")
        paired_summary(args.gsm8k_limit, folder=folder, kvs=KVS)
        return
    from engine.eval_runner.progress import mirror_terminal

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
