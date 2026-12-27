#!/usr/bin/env python3
"""Builds the PyTorch side of the milestone 2 deliverable (internal: not part of the zip).

    python deliverable/package.py <out folder> --checksparse-sparsify <path to Mustafa's package>

Writes <out>/pytorch.zip:
  vector_spatial_quant/   this repo, cut to what the milestone 2 scripts need: the code they import (traced from the
                          entry points below), the inputs they read, and their results
  checksparse_sparsify/   Mustafa's package as it is (CheckSparse and Sparsify), without caches and OS files
  plus the top-level files in deliverable/top/ (README, run.sh, setup), when they exist.

Run it with an environment that has torch and transformers (the results.json filter uses the engine's own identities).
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The scripts behind the milestone 2 results (vector: kl_greedy's rerun; spatial: pytorch_spatial on kl_greedy's KL
# scores; mixed precision: report), the runner they start, and the calibration-set builder rerun calls.
ENTRY = [
    "compression_topics/kl_greedy/scripts/rerun.py",
    "compression_topics/kl_greedy/scripts/preflight.py",
    "compression_topics/spatial/scripts/pytorch_spatial.py",
    "compression_topics/mixed_precision/scripts/report.py",
    "engine/multi_run.py",
    "engine/layer_select/joint_kl/build_calibration_set.py",
]
MODELS = ("llama", "qwen", "codellama")
# What the code reads, and the results. Folders are copied with every tracked file in them.
DATA = [
    "catalog/calibration",                                   # the three calibration sets
    "catalog/lm_eval_tasks/humaneval_codellama",             # HumanEval for base CodeLlama
    *[f"compression_topics/spatial/figures/official_{m}/query_weights.pt" for m in MODELS],
    *[f"compression_topics/kl_greedy/results/{m}/{method}" for m in MODELS for method in ("vector", "spatial")],
    "compression_topics/spatial/pytorch_spatial/isolated",
    "compression_topics/mixed_precision/figures/report",
    "compression_topics/kl_greedy/README.md",
    "compression_topics/spatial/README.md",
]
SKIP = {".DS_Store", "__pycache__", ".venv", "out", "maps_rebuilt", "sets_rebuilt", "runs", ".git"}


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def trace(entries: list[str]) -> list[str]:
    """Every repo module the entry scripts import, directly or not (packages' __init__.py included)."""
    def module_file(name: str) -> Path | None:
        p = ROOT.joinpath(*name.split("."))
        if (p / "__init__.py").exists():
            return p / "__init__.py"
        return p.with_suffix(".py") if p.with_suffix(".py").exists() else None

    seen: set[Path] = set()

    def visit(path: Path) -> None:
        if path in seen:
            return
        seen.add(path)
        package = path.parent.relative_to(ROOT).parts
        for node in ast.walk(ast.parse(path.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = ".".join([*package[:len(package) - node.level + 1], *([base] if base else [])])
                names = [base] + [f"{base}.{a.name}" for a in node.names]
            for name in names:
                parts = name.split(".")
                for i in range(1, len(parts) + 1):
                    found = module_file(".".join(parts[:i]))
                    if found:
                        visit(found)

    for entry in entries:
        visit(ROOT / entry)
    return sorted(str(p.relative_to(ROOT)) for p in seen)


def tracked(paths: list[str]) -> list[str]:
    files = git("ls-files", "-z", "--", *paths).split("\0")
    missing = [p for p in paths if not any(f == p or f.startswith(p.rstrip("/") + "/") for f in files)]
    if missing:
        sys.exit(f"not tracked: {missing}")
    return [f for f in files if f and not (set(Path(f).parts) & SKIP)]


def shipped_results() -> list[dict]:
    """The results.json rows of the shipped task runs (vector and spatial), found by the engine's own identities."""
    from engine.eval_runner.cache import identities_match, simulation_identity
    from engine.eval_runner.index import simulations
    from engine.kv_compress import parse_kv_spec

    runs = [ROOT / f"compression_topics/kl_greedy/results/{m}/vector/tasks_run.json" for m in MODELS]
    runs += [ROOT / f"compression_topics/spatial/pytorch_spatial/isolated/{m}/tasks_run.json" for m in MODELS]
    rows = simulations(ROOT)
    keep, missing = [], []
    for path in runs:
        run = json.loads(path.read_text())
        base = {k: v for k, v in run.items() if k != "configurations"}
        for configuration in run["configurations"]:
            full = {**base, **configuration}
            wanted = simulation_identity({}, full, parse_kv_spec(full["kv"]))
            match = [r for r in rows if identities_match(r["identity"], wanted)]
            if match:
                keep.extend(r for r in match if r not in keep)
            else:
                missing.append(configuration["name"])
    if missing:
        print(f"!! {len(missing)} shipped runs have no row in results.json: {', '.join(missing[:8])} ...")
    return keep


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--checksparse-sparsify", type=Path, required=True, help="Mustafa's package folder")
    p.add_argument("--allow-dirty", action="store_true", help="a trial package from uncommitted files")
    args = p.parse_args()

    if not args.allow_dirty:
        if git("rev-parse", "--abbrev-ref", "HEAD").strip() != "main" or git("status", "--porcelain").strip():
            sys.exit("package from a clean main (or pass --allow-dirty for a trial)")

    code = trace(ENTRY)
    files = sorted(set(code) | set(tracked(DATA)))
    stage = Path(tempfile.mkdtemp())
    top = stage / "pytorch"
    ours = top / "vector_spatial_quant"
    for f in files:
        (ours / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, ours / f)
    rows = shipped_results()
    (ours / "results.json").write_text(json.dumps({"simulations": rows}, indent=1) + "\n")

    theirs = top / "checksparse_sparsify"
    shutil.copytree(args.checksparse_sparsify, theirs, ignore=lambda d, names: [n for n in names if n in SKIP])

    extra = ROOT / "deliverable" / "top"
    if extra.is_dir():
        shutil.copytree(extra, top, dirs_exist_ok=True)
    (top / "VERSION").write_text(f"vector_spatial_quant from LLM_ISA_speedup {git('rev-parse', '--short=12', 'HEAD').strip()}"
                                 f"{' (with uncommitted changes)' if git('status', '--porcelain').strip() else ''}\n")

    print(f"{len(code)} code files, {len(files) - len(code)} data and result files, {len(rows)} results.json rows")
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out.resolve() / "pytorch.zip"
    out.unlink(missing_ok=True)
    subprocess.run(["zip", "-X", "-r", "-q", str(out), "pytorch"], cwd=stage, check=True)
    shutil.rmtree(stage)
    print(f"made {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
