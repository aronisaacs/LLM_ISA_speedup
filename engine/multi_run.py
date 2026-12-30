#!/usr/bin/env python3
"""Execute a run: a sequence of configurations (model + compression + task).

One process per visible CUDA device. Each process keeps the model loaded and
walks its own slice of the list (index modulo the device count). Set
CUDA_VISIBLE_DEVICES to choose which GPUs take part. One GPU, MPS, or CPU
runs in this process.

python engine/multi_run.py --run study.json

--results-root DIR writes results.json under DIR instead of the repo root
(also the skip-existing lookup and the log). --dry-run evaluates but records
nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from engine.eval_runner import (  # noqa: E402
    evaluate,
    load_model_if_needed,
    load_run,
    merge,
    reject_deprecated_kv_keys,
    shorten_result,
    result_output_path,
    write_result_json,
    write_samples,
    split_base_and_configurations,
)
from engine.eval_runner.cache import reuse_cached_result, simulation_identity, identities_match
from engine.eval_runner.index import record_simulation
from engine.eval_runner.progress import format_hms, kv_brief, mirror_terminal, say, summarize_scores
from engine.eval_runner.timing import TimingRecord
from engine.eval_runner.workers import exit_with_parent
from engine.kv_compress import install, parse_kv_spec


def main() -> None:
    exit_with_parent()
    args = _parse_args()
    mirror_terminal(args.results_root or _ROOT)
    if args.worker is None:
        devices = visible_cuda_devices()
        if len(devices) > 1:
            _spawn_workers(args, devices)
            return
    _run_configurations(args)


def visible_cuda_devices() -> list[str]:
    """Ids in CUDA_VISIBLE_DEVICES, or ``0..n-1`` when that variable is unset."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        return [part.strip() for part in raw.split(",") if part.strip()]
    return [str(index) for index in range(_cuda_device_count())]


def configurations_for_worker(configurations, worker: int, workers: int):
    """Global 1-based index plus configuration for this worker's fixed slice."""
    _check_worker(worker, workers)
    return [
        (index, configuration)
        for index, configuration in enumerate(configurations, start=1)
        if (index - 1) % workers == worker
    ]


def worker_command(
    run: str,
    worker: int,
    workers: int,
    skip_existing: bool,
    results_root: Path | None = None,
    dry_run: bool = False,
    write_results: bool = False,
) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--run",
        run,
        "--worker",
        str(worker),
        "--workers",
        str(workers),
    ]
    if skip_existing:
        command.append("--skip-existing")
    if results_root is not None:
        command += ["--results-root", str(results_root)]
    if dry_run:
        command.append("--dry-run")
    if write_results:
        command.append("--write-results")
    return command


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-results", action="store_true",
                        help="Also save per-configuration JSON, including detailed compression statistics")
    parser.add_argument(
        "--run",
        required=True,
        help="Python run (run() or path.py:function) or a JSON list of configurations",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a configuration whose output JSON already has task scores",
    )
    parser.add_argument(
        "--results-root",
        type=lambda text: Path(text).resolve(),
        default=None,
        metavar="PATH",
        help="Directory whose results.json receives the rows (default: repo root)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate but write nothing to results.json",
    )
    parser.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.worker is None) != (args.workers is None):
        parser.error("--worker and --workers must be passed together")
    if args.worker is not None:
        _check_worker(args.worker, args.workers)
    return args


def _spawn_workers(args, devices: list[str]) -> None:
    say(f"workers  {len(devices)} gpus  {','.join(devices)}")
    from engine.eval_runner.workers import run_workers
    run_workers(devices, lambda worker, workers: worker_command(
        args.run, worker, workers, args.skip_existing, args.results_root,
        args.dry_run, args.write_results))


def _run_configurations(args) -> None:
    worker = 0 if args.worker is None else args.worker
    workers = 1 if args.workers is None else args.workers
    base, configurations = split_base_and_configurations(load_run(args.run))
    total = len(configurations)
    mine = configurations_for_worker(configurations, worker, workers)
    label = _device_label(workers)
    if label is None:
        say(f"run  {_run_label(args.run)}  {total} configuration{'s' if total != 1 else ''}")
    else:
        say(f"{label}  {len(mine)} of {total} configurations")
    if args.dry_run:
        _say(label, "dry-run  nothing recorded")
    elif args.results_root is not None:
        _say(label, f"results  {args.results_root / 'results.json'}")

    lm = None
    loaded_model_key = None
    started = time.monotonic()
    finished = 0

    for offset, (index, configuration) in enumerate(mine, start=1):
        reject_deprecated_kv_keys(base, configuration)
        name = configuration.get("name", "configuration")
        kv_spec = parse_kv_spec(merge(base, configuration, "kv", None))
        cached = reuse_cached_result(
            base, configuration, kv_spec, None, skip_unkeyed=args.skip_existing, root=args.results_root
        )
        if cached is not None and getattr(args, "write_results", False):
            # The score index omits detailed gate statistics. A calibration
            # must rerun if its matching detailed result is missing.
            try:
                details = json.loads(result_output_path(base, configuration).read_text())
                matching = identities_match(details.get("simulation", {}), simulation_identity(base, configuration, kv_spec))
            except (OSError, ValueError):
                matching = False
            if not matching:
                cached = None
        if cached is not None:
            _say(label, f"[{index}/{total}]  {cached}  {name}")
            continue
        with TimingRecord(args.results_root or Path(args.run).resolve().parent,
                          name=name, run=args.run, worker=worker,
                          identity=simulation_identity(base, configuration, kv_spec), enabled=not args.dry_run) as timing:
            previous_key = loaded_model_key
            with timing.phase("model_load_or_reuse"):
                lm, loaded_model_key, device, model_args = load_model_if_needed(
                    lm, loaded_model_key, base, configuration
                )
            if loaded_model_key != previous_key:
                _say(label, f"loaded  {device}  {model_args}")
            timing.data.update(device=str(device), model_reloaded=loaded_model_key != previous_key)

            _say(label, f"[{index}/{total}]  {name}  {kv_brief(kv_spec)}  {device}")

            uninstall = install(lm, kv_spec)
            try:
                with timing.phase("evaluation"):
                    results = evaluate(lm, base, configuration, kv_spec, device, model_args)
                    timing.data['samples'] = results.get('n-samples', {})
            finally:
                uninstall()
            if getattr(lm, "rank", 0) == 0 and not args.dry_run:
                if getattr(args, "write_results", False):
                    write_result_json(lm, base, configuration, results,
                                      simulation_identity(base, configuration, kv_spec))
                _record(results, simulation_identity(base, configuration, kv_spec), args.results_root)
                if merge(base, configuration, "log_samples", False):
                    write_samples(base, configuration, results)

        finished += 1
        elapsed = time.monotonic() - started
        remaining_configs = len(mine) - offset
        remaining = (elapsed / finished) * remaining_configs if finished else 0
        _say(
            label,
            f"done   {name}  {summarize_scores(results)}  "
            f"elapsed {format_hms(elapsed)}  eta {format_hms(remaining)}",
        )


def _record(results: dict, identity: dict, root: Path | None = None) -> None:
    short = shorten_result({**results, "simulation": identity})
    samples = None
    counted = short.get("n-samples") or {}
    if counted:
        samples = next(iter(counted.values()))
    budget = compression = None
    compression_target = "kv"
    for task_config in (short.get("configs") or {}).values():
        metadata = (task_config or {}).get("metadata") or {}
        if "kv_budget" in metadata:
            budget = metadata["kv_budget"]
            compression = metadata.get("kv_compression")
            compression_target = metadata.get("compression_target", "kv")
    record_simulation(
        identity,
        short.get("results") or {},
        samples=samples,
        budget=budget,
        planned_compression=compression,
        storage=short.get("storage"),
        compression_target=compression_target,
        dense_share=(short.get("dense_pairs") or {}).get("share"),
        root=root,
    )


def _run_label(run: str) -> str:
    text = str(run)
    marker = ".py:"
    index = text.rfind(marker)
    if index == -1:
        return Path(text).stem
    return f"{Path(text[: index + 3]).stem}:{text[index + len(marker) :]}"


def _device_label(workers: int) -> str | None:
    if workers <= 1:
        return None
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return f"gpu{device}" if device else None


def _say(label: str | None, message: str) -> None:
    if label:
        say(f"{label}  {message}")
    else:
        say(message)


def _check_worker(worker: int, workers: int) -> None:
    if workers < 1:
        raise ValueError("workers must be positive")
    if worker < 0 or worker >= workers:
        raise ValueError(f"worker must be in 0..{workers - 1}")


def _cuda_device_count() -> int:
    import torch

    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.device_count())


if __name__ == "__main__":
    main()
