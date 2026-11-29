import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .checkpoint import checkpoint_settings, load_training_checkpoint
from .data import (
    evenly_spaced_indices,
    get_chain_geometry,
    get_potential_settings,
    load_equilibrium_bundle,
)
from .run import run_training_and_eval


RESULT_COLUMNS = [
    "sweep", "parameter", "value", "repeat", "seed", "frozen_hidden_layers",
    "max_samples", "epochs", "wasserstein_distance", "wasserstein_method", "checkpoint",
]
def _sample_counts(minimum, maximum, count, scale):
    if minimum < 2 or maximum < minimum or count < 2:
        raise ValueError("Need minimum >= 2, maximum >= minimum, and count >= 2")
    points = np.linspace(minimum, maximum, count) if scale == "linear" else np.geomspace(
        minimum, maximum, count,
    )
    counts = np.unique(np.rint(points).astype(int))
    if len(counts) != count:
        raise ValueError("Sample range is too narrow to produce distinct counts")
    return counts.tolist()


def _summarize(rows, directory):
    groups = defaultdict(list)
    for row in rows:
        groups[row["sweep"], int(row["value"])].append(float(row["wasserstein_distance"]))

    labels = {"frozen_layers": "Frozen hidden layers", "training_samples": "Training samples", "epochs": "Training epochs"}
    summary = []
    for name in labels:
        for (sweep, value), results in sorted(groups.items()):
            if sweep == name:
                results = np.asarray(results)
                deviation = float(results.std(ddof=1)) if len(results) > 1 else 0.0
                summary.append({
                    "sweep": name, "value": value, "repeats": len(results),
                    "mean_wasserstein": float(results.mean()),
                    "std_wasserstein": deviation,
                    "standard_error": deviation / np.sqrt(len(results)),
                })

    summary_path = directory / "sweep_summary.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)

    figure_path = directory / "sweep_trends.png"
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, (name, label) in zip(axes, labels.items()):
        points = [row for row in summary if row["sweep"] == name]
        axis.errorbar([r["value"] for r in points], [r["mean_wasserstein"] for r in points],
                      yerr=[r["std_wasserstein"] for r in points], marker="o", capsize=3)
        axis.set(title=label, xlabel=label, ylabel="Wasserstein-2 distance (mean ± SD)")
        axis.grid(True, alpha=0.3)
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)


def _write_json(path, value):
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _read_rows(path):
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != RESULT_COLUMNS:
            raise ValueError(f"Incompatible sweep results header: {path}")
        return list(reader)


def _row_key(row):
    return row["sweep"], int(row["value"]), int(row["repeat"])


def _config(args, model):
    ignored = {"output_dir", "resume_dir", "adopt_legacy_results", "dry_run"}
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ignored
    }
    config["model"] = model
    return config


def _planned_runs(args, sample_counts):
    controls = {
        "frozen_hidden_layers": args.control_freeze,
        "max_samples": args.control_samples,
        "epochs": args.control_epochs,
    }
    sweeps = (
        ("frozen_layers", args.freeze_levels, "frozen_hidden_layers"),
        ("training_samples", sample_counts, "max_samples"),
        ("epochs", args.epoch_values, "epochs"),
    )
    for name, values, parameter in sweeps:
        for value in values:
            for repeat in range(1, args.repeats + 1):
                settings = controls.copy()
                settings[parameter] = int(value)
                yield name, parameter, int(value), repeat, settings


def _arguments(args, model, directory, settings, tag, seed):
    options = {
        "--data": args.data, "--finetune-checkpoint": args.base_checkpoint,
        "--model": model, "--trajectory": args.trajectory, "--period": args.period,
        "--max-samples": settings["max_samples"], "--epochs": settings["epochs"],
        "--freeze-hidden-layers": settings["frozen_hidden_layers"],
        "--holdout-fraction": args.holdout_fraction,
        "--generated-samples": args.generated_samples,
        "--wasserstein-method": args.wasserstein_method, "--seed": seed,
        "--run-tag": tag, "--prediction-dir": directory,
    }
    arguments = [item for pair in options.items() for item in (pair[0], str(pair[1]))]
    arguments.extend(("--finetuning", "--sweep-run"))
    if args.save_checkpoints:
        arguments.append("--save-checkpoint")
    return arguments


def _parser():
    parser = argparse.ArgumentParser(description="Run resumable fine-tuning sweeps.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--sample-min", type=int, default=10_000)
    parser.add_argument("--sample-max", type=int, default=100_000)
    parser.add_argument("--sample-points", type=int, default=10)
    parser.add_argument("--sample-scale", choices=("linear", "log"), default="linear")
    parser.add_argument("--epoch-values", nargs="+", type=int, default=list(range(25, 251, 25)))
    parser.add_argument("--freeze-levels", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--control-samples", type=int, default=100_000)
    parser.add_argument("--control-epochs", type=int, default=100)
    parser.add_argument("--control-freeze", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--holdout-fraction", type=float, default=0.0001)  #of base data i.e. 1e7, so this correspond to 1e3
    parser.add_argument("--trajectory", type=int, default=1)
    parser.add_argument("--period", type=float)
    parser.add_argument("--generated-samples", type=int, default=1_000)
    parser.add_argument("--wasserstein-method", choices=("exact", "sinkhorn", "sliced"), default="sliced")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "predictions" / "finetuning",
    )
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--adopt-legacy-results", action="store_true")
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Save a checkpoint for each completed sweep run.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main():
    parser = _parser()
    args = parser.parse_args()
    if args.adopt_legacy_results and args.resume_dir is None:
        parser.error("--adopt-legacy-results requires --resume-dir")

    args.data = args.data.expanduser().resolve()
    args.base_checkpoint = args.base_checkpoint.expanduser().resolve()
    if not args.data.is_file() or not args.base_checkpoint.is_file():
        parser.error("Training data and base checkpoint must exist")
    if (
        args.repeats < 1 or args.control_samples < 2 or args.control_epochs < 1
        or args.control_freeze not in (0, 1, 2)
    ):
        parser.error("Repeat, control sample/epoch, or freeze settings are invalid")
    if (
        not args.freeze_levels or len(set(args.freeze_levels)) != len(args.freeze_levels)
        or any(level not in (0, 1, 2) for level in args.freeze_levels)
    ):
        parser.error("--freeze-levels must be unique values from 0, 1, and 2")
    if not args.epoch_values or len(set(args.epoch_values)) != len(args.epoch_values) or min(args.epoch_values) < 1:
        parser.error("--epoch-values must be unique positive integers")
    if not 0 < args.holdout_fraction < 1 or args.trajectory < 1 or args.generated_samples < 1:
        parser.error("Holdout fraction, trajectory, or generated sample count is invalid")
    try:
        sample_counts = _sample_counts(
            args.sample_min, args.sample_max, args.sample_points, args.sample_scale,
        )
    except ValueError as error:
        parser.error(str(error))

    potential, barrier_amplitude, barrier_width, well_amplitude = (
        get_potential_settings(args.data)
    )
    archive_period, n_cells = get_chain_geometry(args.data)
    if args.period is None:
        args.period = archive_period if potential == "chain" else 32.0
    if args.period <= 0:
        parser.error("--period must be positive")

    checkpoint = load_training_checkpoint(args.base_checkpoint)
    base_settings = checkpoint_settings(args.base_checkpoint, checkpoint)
    model = base_settings.get("model")
    if model not in {"diffusion", "flow"} or base_settings.get("objective") is not None:
        parser.error("Base checkpoint must identify a supported 2D model")

    data_bundle = load_equilibrium_bundle(
        args.data,
        max(args.control_samples, args.sample_max),
        diffusion_frames=0,
        trajectory=args.trajectory,
        include_diffusion=False,
    )
    _, true_samples, _, _ = data_bundle
    if true_samples.ndim != 2 or true_samples.shape[1] < 2:
        parser.error("Data must contain 2D positions for the requested trajectory")
    available = len(true_samples)
    holdout = max(1, round(available * args.holdout_fraction))
    if max(args.control_samples, args.sample_max) > available - holdout:
        parser.error("A requested training sample count exceeds data remaining after holdout")
    holdout_indices = evenly_spaced_indices(available, holdout)
    training_mask = np.ones(available, dtype=bool)
    training_mask[holdout_indices] = False
    full_samples = true_samples[:, :2].astype(np.float32, copy=False)
    training_pool = full_samples[training_mask]
    validation_data = torch.from_numpy(full_samples[holdout_indices].copy())
    if potential == "chain":
        validation_data[:, 0] = torch.remainder(
            validation_data[:, 0], args.period,
        ) / args.period
    prepared_holdout = training_pool, validation_data

    runs = list(_planned_runs(args, sample_counts))
    total = len(runs)
    output_parent = args.output_dir.expanduser().resolve() / model
    print(
        f"Planned {total} runs: {len(args.freeze_levels)} freeze levels, "
        f"{len(sample_counts)} sample counts, {len(args.epoch_values)} epoch counts, "
        f"{args.repeats} repeats each."
    )
    if potential == "chain":
        print(f"Chain geometry: period={args.period:g}, cells={n_cells}")
    if args.dry_run:
        print(f"Sample counts: {sample_counts}")
        print(f"Epoch counts: {args.epoch_values}")
        print(f"Frozen-layer levels: {args.freeze_levels}")
        output = (
            args.resume_dir.expanduser().resolve()
            if args.resume_dir else output_parent / "<timestamp>"
        )
        print(f"Output folder: {output}")
        return

    sweep_dir = (
        args.resume_dir.expanduser().resolve()
        if args.resume_dir else output_parent / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    if args.resume_dir and (not sweep_dir.is_dir() or sweep_dir.parent.name != model):
        parser.error(f"Invalid {model} sweep folder: {sweep_dir}")
    if not args.resume_dir:
        sweep_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_dir = sweep_dir / "checkpoints"
    if args.save_checkpoints:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_path = sweep_dir / "sweep_results.csv"
    config_path = sweep_dir / "sweep_config.json"
    status_path = sweep_dir / "sweep_status.json"
    rows = _read_rows(results_path) if args.resume_dir else []
    config = _config(args, model)
    if config_path.is_file():
        saved_config = json.loads(config_path.read_text())
        if "save_checkpoints" not in saved_config:
            saved_config["save_checkpoints"] = True
        if saved_config != config:
            parser.error("Sweep settings differ from the saved configuration")
        if saved_config != json.loads(config_path.read_text()):
            _write_json(config_path, saved_config)
    elif rows and not args.adopt_legacy_results:
        parser.error("Legacy results need --adopt-legacy-results after checking their settings")
    else:
        _write_json(config_path, config)

    completed_keys = {_row_key(row) for row in rows}
    completed = len(completed_keys)
    previous = json.loads(status_path.read_text()) if status_path.is_file() else {}
    started_at = previous.get("started_at", datetime.now().astimezone().isoformat(timespec="seconds"))
    elapsed_before = float(previous.get("elapsed_seconds", 0))
    session_started = time.monotonic()
    current_run = None

    def update_status(state, error=None):
        elapsed = elapsed_before + time.monotonic() - session_started
        eta = elapsed / completed * (total - completed) if completed else None
        status = {
            "state": state,
            "started_at": started_at,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "completed_runs": completed,
            "total_runs": total,
            "elapsed_seconds": elapsed,
            "estimated_remaining_seconds": eta,
            "current_run": current_run,
        }
        if error:
            status["error"] = error
        _write_json(status_path, status)
        return elapsed, eta

    print(f"Sweep folder: {sweep_dir}", flush=True)
    print(f"Live status: {status_path}", flush=True)
    try:
        with results_path.open("a" if args.resume_dir else "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS)
            if stream.tell() == 0:
                writer.writeheader()
                stream.flush()
            update_status("running")
            if rows:
                _summarize(rows, sweep_dir)
                print(f"Resuming: {completed}/{total} runs complete.", flush=True)

            for name, parameter, value, repeat, settings in runs:
                key = (name, value, repeat)
                if key in completed_keys:
                    continue
                seed = args.seed + repeat - 1
                tag = f"{name}_{value}_rep{repeat:02d}_seed{seed}"
                run_arguments = _arguments(
                    args,
                    model,
                    checkpoint_dir if args.save_checkpoints else sweep_dir,
                    settings,
                    tag,
                    seed,
                )
                current_run = {
                    "sweep": name,
                    "value": value,
                    "repeat": repeat,
                    "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                }
                update_status("running")
                print(f"Starting [{completed + 1}/{total}] {name}={value}, repeat={repeat}", flush=True)
                run_started = time.monotonic()
                last_progress_report = run_started

                def report_progress():
                    nonlocal last_progress_report
                    if time.monotonic() - last_progress_report < 600:
                        return
                    elapsed, eta = update_status("running")
                    remaining = (
                        str(timedelta(seconds=round(eta)))
                        if eta is not None else "pending first result"
                    )
                    print(
                        f"  Still running; elapsed {timedelta(seconds=round(elapsed))}, "
                        f"estimated sweep time remaining {remaining}.",
                        flush=True,
                    )
                    last_progress_report = time.monotonic()

                result = run_training_and_eval(
                    run_arguments,
                    loaded_bundle=data_bundle,
                    preloaded_checkpoint=checkpoint,
                    pretrained_settings=base_settings,
                    prepared_holdout=prepared_holdout,
                    on_epoch_end=report_progress,
                    data_metadata=(
                        potential, barrier_amplitude, barrier_width, well_amplitude,
                        archive_period, n_cells,
                    ),
                )
                row = {
                    "sweep": name,
                    "parameter": parameter,
                    "value": value,
                    "repeat": repeat,
                    "seed": seed,
                    **settings,
                    "wasserstein_distance": result["wasserstein_distance"],
                    "wasserstein_method": result["wasserstein_method"],
                    "checkpoint": result["checkpoint"],
                }
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                completed_keys.add(key)
                completed += 1
                current_run = None
                _summarize(rows, sweep_dir)
                elapsed, eta = update_status("running")
                remaining = str(timedelta(seconds=round(eta))) if eta is not None else "pending"
                print(
                    f"[{completed}/{total}] {name}={value}, repeat={repeat}: "
                    f"W2={result['wasserstein_distance']}; "
                    f"run {timedelta(seconds=round(time.monotonic() - run_started))}; "
                    f"elapsed {timedelta(seconds=round(elapsed))}; ETA {remaining}",
                    flush=True,
                )
    except KeyboardInterrupt:
        elapsed, eta = update_status("paused")
        remaining = str(timedelta(seconds=round(eta))) if eta is not None else "unknown"
        print(
            f"\nPaused after {completed}/{total} runs. The active run restarts when resumed. "
            f"Use --resume-dir {sweep_dir}. Elapsed {timedelta(seconds=round(elapsed))}; "
            f"ETA {remaining}.",
            flush=True,
        )
        return
    except Exception as error:
        update_status("failed", str(error))
        raise

    update_status("complete")
    print(f"Sweep folder: {sweep_dir}")
    print(f"Run results: {results_path}")
    print(f"Trend summary: {sweep_dir / 'sweep_summary.csv'}")
    print(f"Trend figure: {sweep_dir / 'sweep_trends.png'}")


if __name__ == "__main__":
    main()
