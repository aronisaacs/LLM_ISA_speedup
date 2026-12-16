#!/usr/bin/env python3
"""pytorch_spatial: spatial pair compression on Llama 3.1 8B, Qwen3.5-9B and CodeLlama 7B with per-slot levels 25 / 40 /
47 %, chosen by the isolated greedy on 4-domain KL, then the tasks (Aron, 2026-12-16).

Same method, calibration sets, KL scores, allocator, budgets and tasks as the spatial part of
``compression_topics/kl_greedy/scripts/rerun.py``; only the per-slot levels change:

  levels   every KV slot (one layer's K or V) is dense or at 25 / 40 / 47 % saving (net of the 2-bit pair tags).
           10 and 49 % are dropped, and so is the all-PR0 "p50" map (Aron, 2026-12-16).
  scores   reused, not recomputed: kl_greedy's per-slot KL (``results/<model>/spatial/singles.json``: every slot alone
           at 10/25/40/47/49 %, plus the reference map, every slot at 30 %), scored on the model's 4-domain calibration
           set (WikiText, ARC 5-shot, GSM8K, MBPP; the dense model's own answers, 512 examples) with 32-token windows.
           kl_mean = per-domain KL / reference KL, equal-weight mean over the 4 domains.
  greedy   isolated (rerun.allocate): from dense, raise the slot whose next level adds the least kl_mean per unit of
           net saving, until the mean saving over the KV slots reaches each budget: 10 / 20 / 30 / 35 / 40 / 45 %.
           (The sequential joint-KL climb, tried first, was cancelled: ~4 days of GPU time; Aron, 2026-12-16.)
  tasks    Llama, Qwen: C-Eval 5-shot, GSM8K, HumanEval-instruct; CodeLlama: HumanEval (body-indent prompt). Each
           model-task runs its budgets mildest first and stops after the first one more than 5 points below dense
           (rerun.py's rule). Runs already in results.json are reused: dense, and any map identical to an earlier one.
  window   32 tokens (calibration and tasks); savings are nominal (the window's exact tokens not subtracted).

Outputs: ``compression_topics/spatial/pytorch_spatial/isolated/<model>/`` (``selected_p<budget>.json``,
``selections.json``, ``tasks_run.json``, ``table.txt``). The greedy needs no GPU (seconds); the tasks need GPUs.

  python compression_topics/spatial/scripts/pytorch_spatial.py                    # maps, tasks, tables
  python compression_topics/spatial/scripts/pytorch_spatial.py --through greedy   # maps only (CPU)
  python compression_topics/spatial/scripts/pytorch_spatial.py --models qwen
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compression_topics.kl_greedy.scripts import rerun  # noqa: E402

LEVELS = (25, 40, 47)  # per-slot saving in %, mildest first (Aron, 2026-12-16)
METHOD = "spatial_m2"  # rerun.py's spatial method with these levels and no all-PR0 map
rerun.METHODS[METHOD] = dataclasses.replace(rerun.METHODS["spatial"], levels=LEVELS, uniform=0)
SINGLES = Path("compression_topics/kl_greedy/results")  # relative to ROOT: <model>/spatial/singles.json
OUT = Path("compression_topics/spatial/pytorch_spatial/isolated")  # relative to ROOT
ORDER = ("qwen", "codellama", "llama")
STAGES = ("greedy", "tasks", "table")


def out_dir(args, name: str, method: str = METHOD) -> Path:
    return ROOT / OUT / name


@contextmanager
def our_folders():
    """rerun.py's task and table stages find their files through rerun.out_dir: point it here meanwhile."""
    saved = rerun.out_dir
    rerun.out_dir = out_dir
    try:
        yield
    finally:
        rerun.out_dir = saved


def singles(name: str) -> dict:
    """kl_greedy's per-slot KL scores of the model, checked to cover these levels with the official settings."""
    path = ROOT / SINGLES / name / "spatial" / "singles.json"
    state = json.loads(path.read_text())
    identity = state["identity"]
    step = identity["method_kv"]["pipeline"][0]
    if step.get("window") != 32 or identity["reference_level"] != 30 or not set(LEVELS) <= set(identity["levels"]):
        raise SystemExit(f"{path}: not 32-token windows, the 30 % reference and levels {LEVELS}")
    model = rerun.MODELS[name]
    missing = [f"{s.tag()}_{lvl}" for s in rerun.slots(model) for lvl in LEVELS if f"{s.tag()}_{lvl}" not in state["kl"]]
    if missing or "reference" not in state["kl"]:
        raise SystemExit(f"{path}: missing {len(missing)} scores (e.g. {missing[:3]})")
    return state["kl"]


def greedy(name: str, write: bool = True) -> list[dict]:
    """The isolated greedy maps of every budget; writes selections.json and selected_p<budget>.json."""
    model = rerun.MODELS[name]
    kl = singles(name)
    chosen = [rerun.allocate(METHOD, model, kl, b) for b in rerun.METHODS[METHOD].budgets]
    for s in chosen:
        s["calibration"]["scores_from"] = str(SINGLES / name / "spatial" / "singles.json")
    if write:
        out = out_dir(None, name)
        for s in chosen:
            rerun._write_atomic(out / f"selected_{s['tag']}.json", json.dumps(s, indent=2) + "\n")
        rerun._write_atomic(out / "selections.json", json.dumps(chosen, indent=2) + "\n")
    old = {s["tag"]: s for s in json.loads((ROOT / SINGLES / name / "spatial" / "selections.json").read_text())}
    print(f"[greedy] {name}:  budget    net   K slots at {'/'.join(map(str, LEVELS))}   V slots at {'/'.join(map(str, LEVELS))}"
          "   slots changed vs the 10..49 % map", flush=True)
    for s in chosen:
        count = lambda t: "/".join(  # noqa: E731
            str(sum(1 for a in s["assignment"] if a["target"] == t and a["level"] == lvl)) for lvl in LEVELS)
        before = {(a["layer"], a["target"]): a["level"] for a in old[s["tag"]]["assignment"]} if s["tag"] in old else {}
        now = {(a["layer"], a["target"]): a["level"] for a in s["assignment"]}
        changed = sum(1 for k in set(before) | set(now) if before.get(k, 0) != now.get(k, 0)) if before else "-"
        print(f"   {s['tag']:>6} {s['compression']:7.4f}   {count('k'):<14} {count('v'):<14} {changed}", flush=True)
    return chosen


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=ORDER, default=list(ORDER))
    p.add_argument("--from", dest="start", choices=STAGES, default=STAGES[0])
    p.add_argument("--through", choices=STAGES, default=STAGES[-1])
    p.add_argument("--tasks", dest="task_filter", nargs="+", metavar="TASK", help="tasks stage: only these tasks")
    p.add_argument("--budgets", dest="budget_filter", nargs="+", metavar="TAG",
                   help="tasks stage: only these maps (e.g. p35 p40), plus dense")
    p.add_argument("--no-cutoff", action="store_true", help="tasks stage: run every budget's map")
    return p


def main() -> None:
    args = parser().parse_args()
    args.timing = None  # rerun.py's task stage reads it
    os.chdir(ROOT)  # run files and the query-weight paths are relative to the repo
    first, last = STAGES.index(args.start), STAGES.index(args.through)
    if first > last:
        raise SystemExit(f"--from {args.start} is after --through {args.through}")
    names = [name for name in ORDER if name in args.models]
    from engine.eval_runner.progress import mirror_terminal

    mirror_terminal(ROOT)
    for stage in STAGES[first:last + 1]:
        print(f"=== {stage} ===", flush=True)
        if stage == "greedy":
            for name in names:
                greedy(name)
        elif stage == "tasks":  # one run list for every model: all GPUs busy
            for name in names:
                if not (out_dir(args, name) / "selections.json").exists():
                    raise SystemExit(f"{name}: no selections.json yet; run the greedy first")
            with our_folders():
                rerun.tasks(args, [(name, METHOD) for name in names])
        else:
            with our_folders():
                for name in names:
                    rerun.table(args, name, METHOD)


if __name__ == "__main__":
    main()
