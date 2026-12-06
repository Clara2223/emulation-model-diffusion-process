import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from itertools import combinations, product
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

#log files
def _plot_map(summary, directory, plot_type, plot_axes):
    axis_fields = tuple(
        key for key, value in summary[0].items()
        if key not in {"repeats", "mean_wasserstein"}
        and isinstance(value, (int, float, np.number))
    )
    pairs = (
        [tuple(pair) for pair in plot_axes]
        if plot_axes else list(combinations(axis_fields, 2))
    )
    labels = {
        "max_samples": "Training samples",
        "epochs": "Epochs",
        "frozen_hidden_layers": "Frozen hidden layers",
    }
    if any(x == y or x not in axis_fields or y not in axis_fields for x, y in pairs):
        raise ValueError(f"Plot axes must be distinct numeric columns from {', '.join(axis_fields)}")
    labels = {axis: labels.get(axis, axis.replace("_", " ").title()) for pair in pairs for axis in pair}

    grouped = defaultdict(list)
    for row in summary:
        for x, y in pairs:
            grouped[x, y, row[x], row[y]].append(row["mean_wasserstein"])
    points = {
        pair: [
            (x_value, y_value, float(np.mean(values)))
            for (x, y, x_value, y_value), values in grouped.items() if (x, y) == pair
        ]
        for pair in pairs
    }
    scores = [score for pair_points in points.values() for _, _, score in pair_points]
    limits = (min(scores), max(scores))

    if plot_type == "3d":
        try:
            import plotly.graph_objects as go
        except ImportError as error:
            raise RuntimeError(
                "3D sweep plots require Plotly; install init_problem/requirements-plotting.txt"
            ) from error

        paths = []
        for (x, y), pair_points in points.items():
            path = directory / f"sweep_map_{x}_vs_{y}.html"
            figure = go.Figure(go.Scatter3d(
                x=[point[0] for point in pair_points],
                y=[point[1] for point in pair_points],
                z=[point[2] for point in pair_points],
                mode="markers",
                marker={
                    "size": 5, "color": [point[2] for point in pair_points],
                    "colorscale": "Viridis", "cmin": limits[0], "cmax": limits[1],
                    "colorbar": {"title": "Mean Wasserstein distance"},
                },
            ))
            figure.update_layout(
                title=f"{labels[x]} vs. {labels[y]}",
                template="simple_white",
                scene={
                    "xaxis_title": labels[x], "yaxis_title": labels[y],
                    "zaxis_title": "Mean Wasserstein distance",
                },
            )
            figure.write_html(path, include_plotlyjs="directory")
            paths.append(path)
        return paths

    try:
        import scienceplots  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "2D sweep plots require SciencePlots; install init_problem/requirements-plotting.txt"
        ) from error

    with plt.style.context(["science", "ieee", "no-latex"]):
        figure, axes = plt.subplots(
            1, len(pairs), figsize=(5 * len(pairs), 4.5), squeeze=False,
            constrained_layout=True,
        )
        for axis, (x, y) in zip(axes[0], pairs):
            pair_points = points[x, y]
            scatter = axis.scatter(
                [point[0] for point in pair_points],
                [point[1] for point in pair_points],
                c=[point[2] for point in pair_points],
                cmap="viridis", vmin=limits[0], vmax=limits[1], marker="s", s=65,
            )
            axis.set(xlabel=labels[x], ylabel=labels[y], title=f"{labels[x]} vs. {labels[y]}")
            figure.colorbar(scatter, ax=axis, label="Mean Wasserstein distance")
        path = directory / "sweep_map.png"
        figure.savefig(path, dpi=300)
    plt.close(figure)
    return [path]


def _summarize(rows, directory, mapping=False, plot_type="2d", plot_axes=None):
    if mapping:
        axis_fields = [
            field for field in RESULT_COLUMNS
            if field not in {
                "sweep", "parameter", "value", "repeat", "seed",
                "wasserstein_distance", "wasserstein_method", "checkpoint",
            }
        ]
        groups = defaultdict(list)
        for row in rows:
            key = tuple(int(row[field]) for field in axis_fields)
            groups[key].append(float(row["wasserstein_distance"]))
        summary = [
            {
                **dict(zip(axis_fields, key)),
                "repeats": len(values), "mean_wasserstein": float(np.mean(values)),
            }
            for key, values in sorted(groups.items())
        ]
        with (directory / "sweep_map_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)

        return _plot_map(summary, directory, plot_type, plot_axes)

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
    return [figure_path]


def _write_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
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


def _config(args, model, mapping=False):
    ignored = {
        "output_dir", "resume_dir", "adopt_legacy_results", "dry_run",
        "mapping", "merge", "task_index", "task_count", "workers",
    }
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ignored
    }
    config["model"] = model
    config["plot_type"] = args.plot_type or "2d"
    config["plot_axes"] = args.plot_axes
    if mapping:
        config["mapping"] = "full_factorial"
        config["task_count"] = args.task_count
    return config


def _merge_map(directory, plot_type=None, plot_axes=None):
    config_path = directory / "sweep_map_config.json"
    if not config_path.is_file():
        raise ValueError(f"No task results found in {directory}")
    config = json.loads(config_path.read_text())
    expected = (
        len(_sample_counts(config["sample_min"], config["sample_max"],
                           config["sample_points"], config["sample_scale"]))
        * len(config["epoch_values"]) * len(config["freeze_levels"]) * config["repeats"]
    )
    paths = sorted(directory.glob("sweep_map_results_task_*.csv"))
    rows = [row for path in paths for row in _read_rows(path)]
    keys = {
        tuple(int(row[field]) for field in ("frozen_hidden_layers", "max_samples", "epochs", "repeat"))
        for row in rows
    }
    if len(paths) != int(config["task_count"]) or len(keys) != expected:
        raise ValueError(f"Incomplete or duplicate map results: expected {expected} unique runs")
    rows.sort(key=lambda row: tuple(int(row[field]) for field in (
        "frozen_hidden_layers", "max_samples", "epochs", "repeat",
    )))
    with (directory / "sweep_map_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    figures = _summarize(
        rows, directory, mapping=True,
        plot_type=plot_type or config.get("plot_type", "2d"),
        plot_axes=config.get("plot_axes") if plot_axes is None else plot_axes,
    )
    print(f"Merged {len(rows)} runs in {directory}")
    for figure in figures:
        print(f"Figure: {figure}")


def _launch_local_workers(argv, args, model):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not devices[0]:
        devices = [str(index) for index in range(torch.cuda.device_count())]
    if torch.cuda.is_available() and args.workers > len(devices):
        raise ValueError("On a CUDA host, --workers cannot exceed the visible GPU count")
    directory = args.resume_dir.expanduser().resolve() if args.resume_dir else (
        args.output_dir.expanduser().resolve() / model
        / f"map_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    directory.mkdir(parents=True, exist_ok=args.resume_dir is not None)
    processes = []
    for index in range(args.workers):
        command = [
            sys.executable, "-m", f"{__package__}.sweep", *argv,
            "--workers", "1", "--task-index", str(index),
            "--task-count", str(args.workers), "--resume-dir", str(directory),
        ]
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        if torch.cuda.is_available():
            # Give each local worker one visible CUDA device.
            environment["CUDA_VISIBLE_DEVICES"] = devices[index]
        processes.append(subprocess.Popen(command, env=environment))
    failures = [index for index, process in enumerate(processes) if process.wait()]
    if failures:
        raise RuntimeError(f"Local map workers failed: {failures}")
    _merge_map(directory)


def _planned_runs(args, sample_counts, mapping=False):
    if mapping:
        for frozen, samples, epochs, repeat in product(
            args.freeze_levels, sample_counts, args.epoch_values,
            range(1, args.repeats + 1),
        ):
            yield "map", "combination", 0, repeat, {
                "frozen_hidden_layers": int(frozen),
                "max_samples": int(samples),
                "epochs": int(epochs),
            }
        return


    #non-full map has control values for each of the 3 sweeps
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


#input arguments for the training and evaluation run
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


# parsing command line argument for the sweep script, with a separate parser for the mapping mode
def _parser(mapping=False):
    parser = argparse.ArgumentParser(
        description="Run a resumable full-factorial fine-tuning map."
        if mapping else "Run resumable fine-tuning sweeps."
    )
    parser.add_argument("--mapping", action="store_true", help="Run the full-factorial map.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--sample-min", type=int, default=10_000)
    parser.add_argument("--sample-max", type=int, default=100_000)
    parser.add_argument("--sample-points", type=int, default=10)
    parser.add_argument("--sample-scale", choices=("linear", "log"), default="linear")
    parser.add_argument("--epoch-values", nargs="+", type=int, default=list(range(25, 251, 25)))
    parser.add_argument("--freeze-levels", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--plot-type", choices=("2d", "3d"),
        help="Save a SciencePlots-styled PNG (default) or rotatable interactive 3D HTML plots.",
    )
    parser.add_argument(
        "--plot-axes", nargs=2, action="append", metavar=("X", "Y"),
        help="Plot this numeric axis pair; repeat for multiple pairs (default: all pairs).",
    )
    if not mapping:
        parser.add_argument("--control-samples", type=int, default=100_000)
        parser.add_argument("--control-epochs", type=int, default=100)
        parser.add_argument("--control-freeze", type=int, default=0)
    else:
        parser.add_argument("--workers", type=int, default=1, help="Local parallel workers.")
        # slurm: 1 gpu per task
        parser.add_argument("--task-index", type=int, default=int(os.environ.get(
            "SLURM_ARRAY_TASK_ID", "0",
        )))
        parser.add_argument("--task-count", type=int, default=int(os.environ.get(
            "SLURM_ARRAY_TASK_COUNT", "1",
        )))
        parser.add_argument("--merge", action="store_true", help="Merge completed array-task results.")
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


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--mapping", action="store_true")
    mapping = selector.parse_known_args(argv)[0].mapping
    parser = _parser(mapping)
    args = parser.parse_args(argv)
    if mapping and args.merge:
        if args.resume_dir is None:
            parser.error("--merge requires --resume-dir")
        try:
            _merge_map(
                args.resume_dir.expanduser().resolve(), args.plot_type, args.plot_axes,
            )
        except ValueError as error:
            parser.error(str(error))
        return
    if args.adopt_legacy_results and args.resume_dir is None:
        parser.error("--adopt-legacy-results requires --resume-dir")

    if args.data is None or args.base_checkpoint is None:
        parser.error("--data and --base-checkpoint are required")
    args.data = args.data.expanduser().resolve()
    args.base_checkpoint = args.base_checkpoint.expanduser().resolve()
    if not args.data.is_file() or not args.base_checkpoint.is_file():
        parser.error("Training data and base checkpoint must exist")
    if args.repeats < 1 or (not mapping and (
        args.control_samples < 2 or args.control_epochs < 1
        or args.control_freeze not in (0, 1, 2)
    )):
        parser.error(
            "Repeat count must be positive." if mapping
            else "Repeat, control sample/epoch, or freeze settings are invalid"
        )
    if mapping and (
        args.workers < 1 or args.task_count < 1
        or not 0 <= args.task_index < args.task_count
    ):
        parser.error("--workers/task-count must be positive and task-index in range")
    if mapping and args.workers > 1 and args.task_count > 1:
        parser.error("Use --workers locally or a scheduler task array, not both")
    if mapping and args.task_count > 1 and args.resume_dir is None:
        parser.error("Parallel task shards require a shared --resume-dir")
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

    runs = list(_planned_runs(args, sample_counts, mapping))
    planned_total = len(runs)
    if mapping and args.task_count > planned_total:
        parser.error("--task-count cannot exceed the number of planned runs")
    if mapping and args.workers > 1 and not args.dry_run:
        try:
            print(f"Launching {args.workers} local workers for {planned_total} runs.", flush=True)
            _launch_local_workers(argv, args, model)
        except ValueError as error:
            parser.error(str(error))
        return
    if mapping and args.task_count > 1:
        runs = runs[args.task_index::args.task_count]

    data_bundle = load_equilibrium_bundle(
        args.data,
        args.sample_max if mapping else max(args.control_samples, args.sample_max),
        diffusion_frames=0,
        trajectory=args.trajectory,
        include_diffusion=False,
    )
    _, true_samples, _, _ = data_bundle
    if true_samples.ndim != 2 or true_samples.shape[1] < 2:
        parser.error("Data must contain 2D positions for the requested trajectory")
    available = len(true_samples)
    holdout = max(1, round(available * args.holdout_fraction))
    required_samples = args.sample_max if mapping else max(args.control_samples, args.sample_max)
    if required_samples > available - holdout:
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

    total = len(runs)
    output_parent = args.output_dir.expanduser().resolve() / model
    print(
        f"Planned {planned_total} runs: {len(args.freeze_levels)} freeze levels, "
        f"{len(sample_counts)} sample counts, {len(args.epoch_values)} epoch counts, "
        f"{args.repeats} repeats each."
    )
    if mapping and args.task_count > 1:
        print(f"Task {args.task_index + 1}/{args.task_count} assigned {total} runs.")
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

    run_stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f" if mapping else "%Y%m%d_%H%M%S",
    )
    sweep_dir = args.resume_dir.expanduser().resolve() if args.resume_dir else output_parent / (
        f"map_{run_stamp}" if mapping else run_stamp
    )
    if args.resume_dir and mapping:
        sweep_dir.mkdir(parents=True, exist_ok=True)
    elif args.resume_dir and (not sweep_dir.is_dir() or sweep_dir.parent.name != model):
        parser.error(f"Invalid {model} sweep folder: {sweep_dir}")
    elif not args.resume_dir:
        sweep_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_dir = sweep_dir / "checkpoints"
    if args.save_checkpoints:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    prefix = "sweep_map" if mapping else "sweep"
    suffix = f"_task_{args.task_index:04d}" if mapping and args.task_count > 1 else ""
    results_path = sweep_dir / f"{prefix}_results{suffix}.csv"
    config_path = sweep_dir / f"{prefix}_config.json"
    status_path = sweep_dir / f"{prefix}_status{suffix}.json"
    columns = RESULT_COLUMNS
    rows = _read_rows(results_path) if args.resume_dir else []
    config = _config(args, model, mapping)
    if config_path.is_file():
        saved_config = json.loads(config_path.read_text())
        if "save_checkpoints" not in saved_config:
            saved_config["save_checkpoints"] = True
        if mapping and "task_count" not in saved_config:
            saved_config["task_count"] = 1
        saved_config.setdefault("plot_type", "2d")
        saved_config.setdefault("plot_axes", None)
        if saved_config != config:
            parser.error("Sweep settings differ from the saved configuration")
        if saved_config != json.loads(config_path.read_text()):
            _write_json(config_path, saved_config)
    elif rows and not args.adopt_legacy_results:
        parser.error("Legacy results need --adopt-legacy-results after checking their settings")
    else:
        _write_json(config_path, config)

    completed_keys = {
        tuple(int(row[key]) for key in ("frozen_hidden_layers", "max_samples", "epochs", "repeat"))
        if mapping else _row_key(row)
        for row in rows
    }
    completed = len(completed_keys)
    previous = json.loads(status_path.read_text()) if status_path.is_file() else {}
    started_at = previous.get("started_at", datetime.now().astimezone().isoformat(timespec="seconds"))
    elapsed_before = float(previous.get("elapsed_seconds", 0))
    session_started = time.monotonic()
    last_status_write = session_started - 600
    current_run = None

    def update_status(state, error=None):
        nonlocal last_status_write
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
        now = time.monotonic()
        if (
            not mapping or state != "running" or completed % 10 == 0
            or now - last_status_write >= 600
        ):
            _write_json(status_path, status)
            last_status_write = now
        return elapsed, eta

    print(f"Sweep folder: {sweep_dir}", flush=True)
    print(f"Live status: {status_path}", flush=True)
    try:
        with results_path.open("a" if args.resume_dir else "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            if stream.tell() == 0:
                writer.writeheader()
                stream.flush()
            last_results_flush = time.monotonic()
            update_status("running")
            if rows:
                print(f"Resuming: {completed}/{total} runs complete.", flush=True)

            for name, parameter, value, repeat, settings in runs:
                key = (
                    settings["frozen_hidden_layers"], settings["max_samples"],
                    settings["epochs"], repeat,
                ) if mapping else (name, value, repeat)
                if key in completed_keys:
                    continue
                seed = args.seed + repeat - 1
                tag = (
                    f"map_f{settings['frozen_hidden_layers']}_n{settings['max_samples']}"
                    f"_e{settings['epochs']}_rep{repeat:02d}_seed{seed}"
                    if mapping else f"{name}_{value}_rep{repeat:02d}_seed{seed}"
                )
                run_arguments = _arguments(
                    args,
                    model,
                    checkpoint_dir if args.save_checkpoints else sweep_dir,
                    settings,
                    tag,
                    seed,
                )
                run_description = (
                    f"samples={settings['max_samples']}, epochs={settings['epochs']}, "
                    f"frozen={settings['frozen_hidden_layers']}"
                    if mapping else f"{name}={value}"
                )
                current_run = {
                    "sweep": name,
                    "value": value,
                    "repeat": repeat,
                    "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                }
                if mapping:
                    current_run.update(settings)
                if not mapping:
                    update_status("running")
                    print(
                        f"Starting [{completed + 1}/{total}] {run_description}, repeat={repeat}",
                        flush=True,
                    )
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
                rows.append(row)
                completed_keys.add(key)
                completed += 1
                current_run = None
                now = time.monotonic()
                if (
                    not mapping or completed % 10 == 0
                    or now - last_results_flush >= 600
                ):
                    stream.flush()
                    last_results_flush = now
                elapsed, eta = update_status("running")
                remaining = str(timedelta(seconds=round(eta))) if eta is not None else "pending"
                if not mapping or completed % 10 == 0 or completed == total:
                    print(
                        f"[{completed}/{total}] {run_description}, repeat={repeat}: "
                        f"W2={result['wasserstein_distance']}; "
                        f"run {timedelta(seconds=round(time.monotonic() - run_started))}; "
                        f"elapsed {timedelta(seconds=round(elapsed))}; ETA {remaining}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        elapsed, eta = update_status("paused")
        if rows and (not mapping or args.task_count == 1):
            _summarize(rows, sweep_dir, mapping, args.plot_type or "2d", args.plot_axes)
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
    if mapping and args.task_count > 1:
        print(f"After all array tasks complete, merge with --mapping --merge --resume-dir {sweep_dir}")
    else:
        figures = _summarize(rows, sweep_dir, mapping, args.plot_type or "2d", args.plot_axes)
        print(f"Summary: {sweep_dir / f'{prefix}_summary.csv'}")
        for figure in figures:
            print(f"Figure: {figure}")


if __name__ == "__main__":
    main()
