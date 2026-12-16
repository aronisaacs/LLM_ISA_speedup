#!/usr/bin/env python3
"""pytorch_vector: per-scalar vector compression on Llama 3.1 8B, Qwen3.5-9B and CodeLlama 7B, per-slot levels
chosen by the sequential (joint) greedy on 4-domain KL, then the tasks (Aron, 2026-12-16).

Same method, levels, calibration sets, score and tasks as the vector part of
``compression_topics/kl_greedy/scripts/rerun.py`` (plain ``vector``, not ``vector_rescale``). Two things change:

  search   sequential, as Mustafa's E18 (``engine/layer_select/joint_kl/search.py``) and ``pytorch_spatial.py``:
           from dense, each round scores the next level of the eligible slots with the map built so far
           applied, and keeps the step with the smallest kl_mean increase per unit of saving. Lazy rounds
           (E18's cheap setting): the 16 best estimates, every slot every 5th round. One climb gives nested
           maps for every budget. The isolated greedy in rerun.py scored each slot alone instead.
  budgets  10 / 20 / 30 / 40 / 50 / 55 / 60 / 65 / 70 / 75 %: the climb stops at 75 % (Aron, 2026-12-16; no
           curve passed 70 % in the isolated-greedy run before its 5-point drop). rerun.py went to 80 %.

  levels   every KV slot (one layer's K or V) is dense or keeps 75 / 62.5 / 50 / 37.5 / 25 / 12.5 % of each
           vector's scalars (sparsified 25 ... 87.5 %), net of the one-bit-per-value mask: 18.75 ... 81.25 %
  score    KL(dense || compressed) per domain (WikiText, ARC 5-shot, GSM8K, MBPP; the dense model's own
           answers, 512 examples), divided by the KL of the reference map (every slot at 37 %, rerun.py's),
           equal-weight mean over the 4 domains (kl_mean)
  window   calibration compresses every token (no window); the task runs keep the newest 32 tokens exact
           (``recent_window``), as rerun.py. Savings are nominal (the window's exact tokens not subtracted).
  tasks    Llama, Qwen: C-Eval 5-shot, GSM8K, HumanEval-instruct; CodeLlama: HumanEval (body-indent prompt).
           Each model-task runs its budgets mildest first and stops after the first one more than 5 points
           below dense (rerun.py's rule). Dense rows already in results.json are reused.

Stages: every model's search first (Qwen, CodeLlama, Llama: the shortest first, so a problem shows early),
then all task runs on all GPUs, then the tables. Everything resumes: the search from its ``state.json``,
task rows from results.json. Outputs: ``compression_topics/vector/pytorch_vector/<model>/``
(``selected_p<budget>.json``, ``selections.json``, ``history.jsonl``, ``state.json``, ``tasks_run.json``,
``table.txt``).

  python compression_topics/vector/scripts/pytorch_vector.py                      # everything
  python compression_topics/vector/scripts/pytorch_vector.py --models qwen        # one model
  python compression_topics/vector/scripts/pytorch_vector.py --through search     # maps only, no tasks
  python compression_topics/vector/scripts/pytorch_vector.py --timing 4 --models llama  # 4 ex/domain, 2 rounds

GPUs: one KL scorer, and later one task worker, per visible GPU. The log is the terminal (slurm's output file)
only: ``logs/multi_run.log`` is left to ``pytorch_spatial.py``, which may run beside this on the DGX.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compression_topics.kl_greedy.scripts import rerun  # noqa: E402
from engine.layer_select.apply import kv_for_assignment  # noqa: E402
from engine.layer_select.joint_kl.search import SearchConfig, run_search  # noqa: E402
from engine.layer_select.rungs import Rung  # noqa: E402
from engine.layer_select.slots import Slot  # noqa: E402

METHOD = "vector"
LEVELS = rerun.METHODS[METHOD].levels  # 25 ... 87.5 % of each vector, mildest first
BUDGETS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)  # climb stops at 75 % (Aron, 2026-12-16)
REFERENCE_LEVEL = rerun.METHODS[METHOD].reference  # every slot at 37 %, as rerun.py's vector singles
LAZY_TOP, FULL_EVERY = 16, 5  # E18's lazy setting
OUT = Path("compression_topics/vector/pytorch_vector")  # relative to ROOT
ORDER = ("qwen", "codellama", "llama")  # shortest search first
STAGES = ("search", "tasks", "table")


def out_dir(args, name: str, method: str = METHOD) -> Path:
    return ROOT / OUT / (f"timing_{args.timing}" if args.timing else "") / name


@contextmanager
def our_folders():
    """rerun.py's task and table stages find their files through rerun.out_dir: point it here meanwhile."""
    saved = rerun.out_dir
    rerun.out_dir = out_dir
    try:
        yield
    finally:
        rerun.out_dir = saved


def rungs(name: str) -> tuple[Rung, ...]:
    """The levels with their net saving (depends only on the model's head size and the slot's target)."""
    model = rerun.MODELS[name]
    slot = rerun.slots(model)[0]
    return tuple(Rung(level, rerun.saving(METHOD, model, slot, level)) for level in LEVELS)


def config(args, name: str, meta: dict, examples: int) -> SearchConfig:
    model = rerun.MODELS[name]
    slots = tuple(rerun.slots(model))
    return SearchConfig(
        method_kv=rerun.template(METHOD, model),  # calibration: every token compressed, no window
        rungs=rungs(name),
        slots=slots,
        budgets=BUDGETS,
        reference={slot: REFERENCE_LEVEL for slot in slots},
        lazy_top=args.lazy_top,
        full_every=args.full_every,
        max_rounds=2 if args.timing else None,
        extra={"model": model.pretrained, "manifest_sha256": meta["manifest_sha256"], "examples": examples,
               "reference_map": f"every slot at {REFERENCE_LEVEL} %", "study": "pytorch_vector"},
    )


def selections(name: str, snapshots: list[dict]) -> list[dict]:
    """The search's budget maps in the form rerun.py's task stage reads: ``kv`` is what the tasks run (newest
    32 tokens exact), ``calibration_kv`` what the KL scored (no window)."""
    model = rerun.MODELS[name]
    tasks_template = rerun.template(METHOD, model, tasks=True)
    found = []
    for snap in sorted(snapshots, key=lambda s: s["budget"]):
        assignment = {Slot(a["layer"], a["target"]): a["level"] for a in snap["assignment"]}
        found.append({**snap, "kv_layers": list(model.kv_layers),
                      "kv": kv_for_assignment(tasks_template, assignment), "calibration_kv": snap["kv"]})
    return found


def search(args, name: str, score=None) -> list[dict]:
    """The sequential climb for one model; writes selections.json. ``score`` replaces the GPU scorer (tests)."""
    from engine.layer_select.joint_kl import calibration_set

    model = rerun.MODELS[name]
    out = out_dir(args, name)
    if score is None:
        rows, meta = calibration_set.load(rerun.calibration_dir(model), per_domain=args.timing)
        if meta["model"] != model.pretrained:
            raise SystemExit(f"calibration set is for {meta['model']}, not {model.pretrained}")
        cfg = config(args, name, meta, len(rows))
        from engine.layer_select.joint_kl.pool import ScorerPool

        devices = rerun._devices()
        print(f"[search] {name}: {len(cfg.slots)} slots, levels {LEVELS}, {len(rows)} examples, "
              f"devices {devices} -> {out.relative_to(ROOT)}", flush=True)
        pool = ScorerPool(devices, rows, meta, cfg.method_kv, model=model.pretrained)
        try:
            dense = pool({"dense": {}})["dense"]  # dense against itself: must be 0
            if any(abs(v) > 1e-6 for v in dense.values()):
                raise RuntimeError(f"dense-vs-dense KL is not 0: {dense}")
            snapshots = run_search(pool, cfg, out, log=lambda *a: print(*a, flush=True))
        finally:
            pool.close()
    else:
        cfg = config(args, name, {"manifest_sha256": "test"}, 0)
        snapshots = run_search(score, cfg, out, log=lambda *a: None)
    if cfg.max_rounds is not None:
        return snapshots
    chosen = selections(name, snapshots)
    rerun._write_atomic(out / "selections.json", json.dumps(chosen, indent=2) + "\n")
    print(f"[search] {name}:  budget    net   K slots at {'/'.join(map(str, LEVELS))}   V slots", flush=True)
    for s in chosen:
        count = lambda t: "/".join(  # noqa: E731
            str(sum(1 for a in s["assignment"] if a["target"] == t and a["level"] == level)) for level in LEVELS)
        print(f"   {s['tag']:>6} {s['compression']:7.4f}   {count('k'):<28} {count('v')}", flush=True)
    return chosen


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=ORDER, default=list(ORDER))
    p.add_argument("--from", dest="start", choices=STAGES, default=STAGES[0])
    p.add_argument("--through", choices=STAGES, default=STAGES[-1])
    p.add_argument("--lazy-top", type=int, default=LAZY_TOP, help="0 = score every slot every round")
    p.add_argument("--full-every", type=int, default=FULL_EVERY)
    p.add_argument("--tasks", dest="task_filter", nargs="+", metavar="TASK", help="tasks stage: only these tasks")
    p.add_argument("--budgets", dest="budget_filter", nargs="+", metavar="TAG",
                   help="tasks stage: only these maps (e.g. p50 p60), plus dense")
    p.add_argument("--no-cutoff", action="store_true", help="tasks stage: run every budget's map")
    p.add_argument("--timing", type=int, metavar="N", help="N examples per domain, 2 rounds, own folder, no tasks")
    return p


def main() -> None:
    args = parser().parse_args()
    os.chdir(ROOT)  # run files are relative to the repo
    first, last = STAGES.index(args.start), STAGES.index(args.through)
    if first > last:
        raise SystemExit(f"--from {args.start} is after --through {args.through}")
    stages = STAGES[first:last + 1]
    if args.timing:
        stages = ("search",)
    names = [name for name in ORDER if name in args.models]
    for stage in stages:
        print(f"=== {stage} ===", flush=True)
        if stage == "search":
            for name in names:
                search(args, name)
        elif stage == "tasks":  # one run list for every model: all GPUs busy
            for name in names:
                if not (out_dir(args, name) / "selections.json").exists():
                    raise SystemExit(f"{name}: no selections.json yet; run the search first")
            with our_folders():
                rerun.tasks(args, [(name, METHOD) for name in names])
        else:
            with our_folders():
                for name in names:
                    rerun.table(args, name, METHOD)


if __name__ == "__main__":
    main()
