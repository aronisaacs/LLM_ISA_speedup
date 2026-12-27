#!/usr/bin/env python3
"""Spatial's query calibration alone: E[q^2] per layer, KV head and dimension, the weights of its query-aware key error.

    python compression_topics/spatial/scripts/query_weights.py --model llama|qwen|codellama

Writes ``compression_topics/spatial/figures/official_<model>/query_weights.pt``, the file every spatial run reads, from
dense WikiText-2 train prefixes (2 chunks, the first 1536 tokens of each), with the settings the shipped weights were
made with (``ladder.py``'s plan). One GPU, a few minutes. An existing file is kept, unless ``--replace`` is given:
then it is moved to ``query_weights_shipped.pt`` (once; a later replace overwrites the new file).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from compression_topics.spatial.scripts import ladder, study  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(ladder.MODELS), required=True)
    p.add_argument("--replace", action="store_true", help="calibrate again even if the file exists")
    args = p.parse_args()
    model_args, tasks, shape = ladder.MODELS[args.model]
    out = (ROOT / f"compression_topics/spatial/figures/official_{args.model}").resolve()
    weights = out / "query_weights.pt"
    if weights.exists():
        if not args.replace:
            print(f"{weights.relative_to(ROOT)} exists; --replace calibrates again")
            return
        kept = weights.with_name("query_weights_shipped.pt")
        if kept.exists():
            weights.unlink()
        else:
            weights.rename(kept)
    out.mkdir(parents=True, exist_ok=True)
    study.calibrate_queries(ladder.plan(out, tasks=tasks, model_args=model_args, **shape))
    print(f"wrote {weights.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
