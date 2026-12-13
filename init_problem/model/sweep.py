import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import torch

from .checkpoint import checkpoint_settings, load_training_checkpoint
from .data import (
    evenly_spaced_indices,
    get_chain_geometry,
    get_potential_settings,
    load_equilibrium_bundle,
)
from .predict import RESULTS_VIEWS, log_sweep_summary, plot_checkpoint
from .run import run_training_and_eval


RESULT_COLUMNS = [
    "sweep", "parameter", "value", "repeat", "seed", "frozen_hidden_layers",
    "max_samples", "epochs", "wasserstein_distance",
    "potential_energy_wasserstein_distance", "wasserstein_method", "checkpoint",
]
LEGACY_RESULT_COLUMNS = [
    field for field in RESULT_COLUMNS
    if field != "potential_energy_wasserstein_distance"
]
WASSERSTEIN_TEST_SIZE = 1_000
DEFAULT_3D_AXES = ("epochs", "max_samples", "frozen_hidden_layers")
MAP_TITLE_SIZE = 38
MAP_LABEL_SIZE = 38
MAP_TICK_SIZE = 35
MAP_VALUE_SIZE = 30
MAP_LEGEND_SIZE = 28


def _split_wasserstein_test_samples(samples):
    samples = np.asarray(samples)
    if samples.ndim != 2 or samples.shape[1] < 2:
        raise ValueError("Wasserstein test data must contain 2D position samples")
    if len(samples) < WASSERSTEIN_TEST_SIZE:
        raise ValueError(
            f"Sweep requires at least {WASSERSTEIN_TEST_SIZE} samples "
            "for its fixed Wasserstein test set"
        )

    test_indices = evenly_spaced_indices(len(samples), WASSERSTEIN_TEST_SIZE)
    training_mask = np.ones(len(samples), dtype=bool)
    training_mask[test_indices] = False
    return samples[training_mask].copy(), samples[test_indices, :2].copy()


def _axis_label(axis, labels):
    unit = " (1e3)" if axis == "max_samples" else ""
    return f"{labels[axis]}{unit}"


def _sample_count_tick(value, _position):
    return f"{value / 1_000:.3g}"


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
def _plot_map(
    summary, directory, plot_type, plot_axes, sample_scale="linear", figure_label=None,
):
    axes = tuple(
        key for key, value in summary[0].items()
        if key not in {"repeats", "mean_wasserstein"}
        and isinstance(value, (int, float, np.number))
    )
    labels = {
        "max_samples": "Training samples",
        "epochs": "Epochs",
        "frozen_hidden_layers": "Frozen hidden layers",
    }
    labels = {axis: labels.get(axis, axis.replace("_", " ").title()) for axis in axes}

    if plot_type == "3d":
        if plot_axes:
            if len(plot_axes) != 1 or len(plot_axes[0]) not in (2, 3):
                raise ValueError("A 3D plot accepts one pair or one triple of axes")
            plot_axes = tuple(plot_axes[0])
            if len(plot_axes) == 2:
                remaining = next(
                    (axis for axis in DEFAULT_3D_AXES if axis in axes and axis not in plot_axes),
                    None,
                )
                if remaining is None:
                    raise ValueError("Could not infer the third 3D axis; provide three axes")
                plot_axes += (remaining,)
        else:
            plot_axes = tuple(axis for axis in DEFAULT_3D_AXES if axis in axes)
        if len(plot_axes) != 3 or len(set(plot_axes)) != 3 or any(
            axis not in axes for axis in plot_axes
        ):
            raise ValueError(f"3D axes must be three distinct numeric columns from {', '.join(axes)}")

        grouped = defaultdict(list)
        for row in summary:
            grouped[tuple(row[axis] for axis in plot_axes)].append(row["mean_wasserstein"])
        points = [
            (*coordinates, float(np.mean(scores)))
            for coordinates, scores in sorted(grouped.items())
        ]
        limits = (
            min(point[3] for point in points),
            max(point[3] for point in points),
        )
        try:
            import plotly.graph_objects as go
        except ImportError as error:
            raise RuntimeError(
                "3D sweep plots require Plotly; install init_problem/requirements-plotting.txt"
            ) from error
        path = directory / "sweep_map_3d.html"
        figure = go.Figure(go.Scatter3d(
            x=[point[0] for point in points],
            y=[point[1] for point in points],
            z=[point[2] for point in points],
            mode="markers",
            marker={
                "size": 9, "color": [point[3] for point in points],
                "colorscale": "Viridis", "cmin": limits[0], "cmax": limits[1],
                "colorbar": {
                    "title": {"text": "Mean Wasserstein distance", "font": {"size": MAP_LABEL_SIZE}},
                    "tickfont": {"size": 22},
                },
            },
        ))
        figure.update_layout(
            title={"text": "Sweep map", "font": {"size": 36}},
            font={"size": 22}, template="simple_white",
            scene={
                f"{dimension}axis": {
                    "title": {
                        "text": _axis_label(axis, labels),
                        "font": {"size": MAP_LABEL_SIZE},
                    },
                    "tickfont": {"size": MAP_TICK_SIZE},
                    **({
                        "tickvals": sorted({point[index] for point in points}),
                        "ticktext": [
                            _sample_count_tick(value, None)
                            for value in sorted({point[index] for point in points})
                        ],
                    } if axis == "max_samples" else {}),
                }
                for index, (dimension, axis) in enumerate(zip("xyz", plot_axes))
            },
        )
        figure.write_html(path, include_plotlyjs="directory")
        return [path]

    pairs = [tuple(pair) for pair in plot_axes] if plot_axes else [("max_samples", "epochs")]
    if any(len(pair) != 2 for pair in pairs) or any(
        x == y or x not in axes or y not in axes for x, y in pairs
    ):
        raise ValueError(f"2D plot axes must be distinct numeric columns from {', '.join(axes)}")
    points = {}
    for x, y in pairs:
        facet_axes = tuple(axis for axis in axes if axis not in (x, y))
        groups = defaultdict(list)
        for row in summary:
            groups[tuple(row[axis] for axis in facet_axes)].append(
                (row[x], row[y], row["mean_wasserstein"]),
            )
        points[x, y] = groups
    scores = [
        point[2] for groups in points.values()
        for values in groups.values() for point in values
    ]
    limits = min(scores), max(scores)
    try:
        import scienceplots  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "2D sweep plots require SciencePlots; install init_problem/requirements-plotting.txt"
        ) from error
    paths = []
    with plt.style.context(["science", "ieee", "no-latex"]):
        with plt.rc_context({
            "font.size": 26, "axes.labelsize": MAP_LABEL_SIZE,
            "axes.titlesize": MAP_TITLE_SIZE,
            "xtick.labelsize": MAP_TICK_SIZE, "ytick.labelsize": MAP_TICK_SIZE,
            "legend.fontsize": MAP_LEGEND_SIZE,
        }):
            for (x, y), groups in points.items():
                facet_axes = tuple(axis for axis in axes if axis not in (x, y))
                for facet_values, values in sorted(groups.items()):
                    facet_label = ", ".join(
                        f"{labels.get(axis, axis.replace('_', ' ').title())} = {value}"
                        for axis, value in zip(facet_axes, facet_values)
                    )
                    title = f"{labels[x]} vs. {labels[y]}"
                    if facet_label:
                        title = f"{title}\n{facet_label}"
                    suffix = "_".join(
                        f"{axis}_{value}" for axis, value in zip(facet_axes, facet_values)
                    )
                    path = directory / (
                        f"sweep_map_{x}_vs_{y}_{suffix}.png" if suffix
                        else f"sweep_map_{x}_vs_{y}.png"
                    )
                    matrix_plot = (
                        plot_axes is None
                        and (x, y) == ("max_samples", "epochs")
                        and facet_axes == ("frozen_hidden_layers",)
                    )
                    figure = plt.figure(figsize=(22, 16), constrained_layout=True)
                    grid = figure.add_gridspec(
                        1, 3, width_ratios=(1, 0.12, 0.8),
                    )
                    axis = figure.add_subplot(grid[0, 0])
                    colorbar_axis = figure.add_subplot(grid[0, 1])
                    legend_axis = figure.add_subplot(grid[0, 2])
                    minimum = min(values, key=lambda point: point[2])
                    minimum_parameters = [
                        (x, minimum[0]), (y, minimum[1]),
                        *zip(facet_axes, facet_values),
                    ]
                    minimum_label = "\n".join([
                        f"Mean Wasserstein: {minimum[2]:.6g}",
                        *(f"{labels[parameter]}: {value}"
                          for parameter, value in minimum_parameters),
                    ])
                    legend_axis.set_axis_off()
                    if matrix_plot:
                        x_values = sorted({point[0] for point in values})
                        y_values = sorted({point[1] for point in values})
                        matrix_font_size = max(
                            10, min(MAP_VALUE_SIZE, 260 / max(len(x_values), len(y_values))),
                        )
                        x_indices = {value: index for index, value in enumerate(x_values)}
                        y_indices = {value: index for index, value in enumerate(y_values)}
                        matrix = np.full((len(y_values), len(x_values)), np.nan)
                        for sample_count, epoch_count, score in values:
                            matrix[y_indices[epoch_count], x_indices[sample_count]] = score
                        image = axis.imshow(
                            matrix, origin="lower", interpolation="none", aspect="equal",
                            cmap="viridis", vmin=limits[0], vmax=limits[1],
                        )
                        colorbar = figure.colorbar(image, cax=colorbar_axis)
                        colorbar.set_label(
                            "Mean Wasserstein distance", fontsize=MAP_LABEL_SIZE,
                        )
                        colorbar.ax.tick_params(labelsize=MAP_TICK_SIZE)
                        axis.set_xticks(
                            range(len(x_values)),
                            [_sample_count_tick(value, None) for value in x_values],
                            rotation=90, ha="center",
                        )
                        axis.set_yticks(range(len(y_values)), [str(value) for value in y_values])
                        axis.set_xlim(-0.5, len(x_values) - 0.5)
                        axis.set_ylim(-0.5, len(y_values) - 0.5)
                        axis.set_xlabel(
                            _axis_label(x, labels), fontsize=MAP_LABEL_SIZE, labelpad=16,
                        )
                        axis.set_ylabel(
                            _axis_label(y, labels), fontsize=MAP_LABEL_SIZE, labelpad=16,
                        )
                        axis.set_title(title, fontsize=MAP_TITLE_SIZE, pad=24)
                        axis.tick_params(axis="both", labelsize=matrix_font_size, pad=6)

                        norm = Normalize(vmin=limits[0], vmax=limits[1])
                        colormap = plt.get_cmap("viridis")
                        for row_index in range(len(y_values)):
                            for column_index in range(len(x_values)):
                                value = matrix[row_index, column_index]
                                if np.isnan(value):
                                    continue
                                red, green, blue, _ = colormap(norm(value))
                                text_color = (
                                    "black" if 0.299 * red + 0.587 * green + 0.114 * blue > 0.5
                                    else "white"
                                )
                                axis.text(
                                    column_index, row_index, f"{value:.3g}",
                                    ha="center", va="center", color=text_color,
                                    fontsize=matrix_font_size,
                                )
                        best_x = x_indices[minimum[0]]
                        best_y = y_indices[minimum[1]]
                        axis.add_patch(Rectangle(
                            (best_x - 0.5, best_y - 0.5), 1, 1,
                            fill=False, edgecolor="white", linewidth=4,
                        ))
                        axis.add_patch(Rectangle(
                            (best_x - 0.5, best_y - 0.5), 1, 1,
                            fill=False, edgecolor="#d62728", linewidth=2,
                        ))
                        legend_axis.text(
                            0.02, 0.98,
                            f"Minimum distance found\n{minimum_label}",
                            va="top", fontsize=MAP_LEGEND_SIZE,
                            bbox={"boxstyle": "round,pad=0.8", "facecolor": "white",
                                  "edgecolor": "#d62728", "linewidth": 1.5},
                        )
                        figure.canvas.draw()
                        colorbar_position = colorbar_axis.get_position()
                        matrix_position = axis.get_position()
                        colorbar_axis.set_position((
                            colorbar_position.x0, matrix_position.y0,
                            colorbar_position.width, matrix_position.height,
                        ))
                        figure.set_layout_engine(None)
                    else:
                        scatter = axis.scatter(
                            [point[0] for point in values], [point[1] for point in values],
                            c=[point[2] for point in values], cmap="viridis",
                            vmin=limits[0], vmax=limits[1], marker="s", s=300, zorder=3,
                        )
                        axis.scatter(
                            [minimum[0]], [minimum[1]], marker="x", s=900,
                            color="white", linewidths=8, zorder=1,
                        )
                        axis.scatter(
                            [minimum[0]], [minimum[1]], marker="x", s=600,
                            color="#d62728", linewidths=4.5, zorder=2,
                        )
                        axis.scatter(
                            [minimum[0]], [minimum[1]], c=[minimum[2]],
                            cmap="viridis", vmin=limits[0], vmax=limits[1],
                            marker="s", s=300, zorder=12,
                        )
                        axis.set_xlabel(
                            _axis_label(x, labels), fontsize=MAP_LABEL_SIZE, labelpad=16,
                        )
                        axis.set_ylabel(
                            _axis_label(y, labels), fontsize=MAP_LABEL_SIZE, labelpad=16,
                        )
                        axis.set_title(title, fontsize=MAP_TITLE_SIZE, pad=24)
                        axis.tick_params(
                            axis="both", labelsize=MAP_TICK_SIZE, pad=10, length=7, width=1.7,
                        )
                        if x == "max_samples":
                            axis.xaxis.set_major_formatter(FuncFormatter(_sample_count_tick))
                        if y == "max_samples":
                            axis.yaxis.set_major_formatter(FuncFormatter(_sample_count_tick))
                        colorbar = figure.colorbar(scatter, cax=colorbar_axis)
                        colorbar.set_label(
                            "Mean Wasserstein distance", fontsize=MAP_LABEL_SIZE, labelpad=22,
                        )
                        colorbar.ax.tick_params(
                            labelsize=MAP_TICK_SIZE, length=6, width=1.5,
                        )
                        legend_axis.plot(
                            [], [], marker="x", linestyle="none", color="#d62728",
                            markersize=18, markeredgewidth=4, label=minimum_label,
                        )
                        legend_axis.legend(
                            loc="upper left", fontsize=MAP_LEGEND_SIZE,
                            title="Minimum distance found", title_fontsize=30,
                            frameon=True, framealpha=1,
                            borderpad=1.5, labelspacing=1.3, handletextpad=1.3,
                        )
                    if figure_label:
                        legend_axis.text(
                            0.02, 0.02, figure_label, transform=legend_axis.transAxes,
                            ha="left", va="bottom", fontsize=14, color="dimgray",
                        )
                    figure.savefig(path, dpi=300)
                    plt.close(figure)
                    paths.append(path)
            if plot_type == "2d":
                paths.extend(
                    _plot_sample_curves(
                        summary, directory, labels, sample_scale, figure_label,
                    )
                )
    return paths


def _plot_sample_curves(
    summary, directory, labels, sample_scale="linear", figure_label=None,
):
    groups = defaultdict(list)
    for row in summary:
        groups[int(row["frozen_hidden_layers"])].append(row)
    paths = []
    for frozen_layers, rows in sorted(groups.items()):
        by_epochs = defaultdict(list)
        for row in rows:
            by_epochs[int(row["epochs"])].append(row)
        figure = plt.figure(figsize=(22, 14), constrained_layout=True)
        grid = figure.add_gridspec(1, 2, width_ratios=(1, 0.32))
        axis = figure.add_subplot(grid[0, 0])
        legend_axis = figure.add_subplot(grid[0, 1])
        legend_axis.set_axis_off()
        line_styles = ("-", "--", ":", "-.")
        for index, (epoch_count, points) in enumerate(sorted(by_epochs.items())):
            points.sort(key=lambda row: int(row["max_samples"]))
            line_style = (
                line_styles[index] if index < len(line_styles)
                else (0, (index + 1, 2, 1, 2))
            )
            axis.plot(
                [int(row["max_samples"]) for row in points],
                [float(row["mean_wasserstein"]) for row in points],
                marker="o", markersize=10, linewidth=3,
                linestyle=line_style, label=f"{epoch_count}",
            )
        if sample_scale == "log":
            axis.set_xscale("log")
        sample_counts = sorted({int(row["max_samples"]) for row in rows})
        if len(sample_counts) <= 10:
            axis.set_xticks(sample_counts)
        axis.set_title(
            f"Frozen hidden layers = {frozen_layers}",
            fontsize=MAP_TITLE_SIZE, pad=18,
        )
        axis.set_xlabel(
            _axis_label("max_samples", labels), fontsize=MAP_LABEL_SIZE, labelpad=16,
        )
        axis.set_ylabel("Mean Wasserstein distance", fontsize=MAP_LABEL_SIZE, labelpad=16)
        axis.tick_params(axis="both", labelsize=MAP_TICK_SIZE, pad=10)
        axis.xaxis.set_major_formatter(FuncFormatter(_sample_count_tick))
        axis.grid(True, alpha=0.3)
        legend_axis.legend(
            *axis.get_legend_handles_labels(), loc="upper left", title="Epochs",
            fontsize=MAP_LEGEND_SIZE, title_fontsize=30, frameon=True, framealpha=1,
            borderpad=1.5, labelspacing=1.0,
            ncol=max(1, (len(by_epochs) + 19) // 20),
        )
        if figure_label:
            legend_axis.text(
                0.02, 0.02, figure_label, transform=legend_axis.transAxes,
                ha="left", va="bottom", fontsize=14, color="dimgray",
            )
        figure_path = directory / f"sweep_map_samples_vs_wasserstein_frozen_{frozen_layers}.png"
        figure.savefig(figure_path, dpi=300)
        plt.close(figure)
        paths.append(figure_path)
    return paths


def _plot_optimal_predictions(
    rows, summary, directory, plot_axes, results_view, allow_incomplete=False,
):
    axes = tuple(
        key for key, value in summary[0].items()
        if key not in {"repeats", "mean_wasserstein"}
        and isinstance(value, (int, float, np.number))
    )
    pairs = [tuple(pair) for pair in plot_axes] if plot_axes else [("max_samples", "epochs")]
    paths = []
    for x, y in pairs:
        facet_axes = tuple(axis for axis in axes if axis not in (x, y))
        groups = defaultdict(list)
        for row in summary:
            groups[tuple(row[axis] for axis in facet_axes)].append(row)
        for _, settings in sorted(groups.items()):
            best = min(settings, key=lambda row: row["mean_wasserstein"])
            matches = [
                row for row in rows
                if (allow_incomplete or int(row["repeat"]) == 1)
                and all(int(row[axis]) == int(best[axis]) for axis in axes)
            ]
            if not matches or (len(matches) != 1 and not allow_incomplete):
                if allow_incomplete:
                    print(
                        "Warning: no completed run is available for the minimum "
                        f"map point {dict(zip(axes, (best[axis] for axis in axes)))}; "
                        "skipping its optimal prediction figure.",
                        file=sys.stderr,
                    )
                    continue
                raise ValueError(
                    "Cannot identify the first-repeat checkpoint for the minimum "
                    f"map point {dict(zip(axes, (best[axis] for axis in axes)))}"
                )
            matches.sort(key=lambda row: int(row["repeat"]) != 1)
            result = matches[0]
            checkpoint_text = result.get("checkpoint", "").strip()
            if not checkpoint_text:
                print(
                    "Warning: no first-repeat checkpoint is recorded for the "
                    f"minimum map point {dict(zip(axes, (best[axis] for axis in axes)))}; "
                    "skipping its optimal prediction figure.",
                    file=sys.stderr,
                )
                continue
            checkpoint = Path(checkpoint_text)
            if not checkpoint.is_file():
                print(
                    f"Warning: optimal map checkpoint is missing: {checkpoint}; "
                    "skipping its prediction figure.",
                    file=sys.stderr,
                )
                continue
            generated_path = checkpoint.with_name(
                f"{checkpoint.stem.removesuffix('_checkpoint')}_generated.npz"
            )
            if not generated_path.is_file():
                print(
                    "Warning: saved samples for the exact Wasserstein comparison "
                    f"are missing: {generated_path}; skipping its prediction figure.",
                    file=sys.stderr,
                )
                continue
            with np.load(generated_path) as generated_archive:
                required = {
                    "wasserstein_validation", "wasserstein_generated",
                    "wasserstein_distance_value", "wasserstein_method",
                }
                if not required.issubset(generated_archive.files):
                    print(
                        "Warning: saved samples do not contain the exact "
                        f"Wasserstein inputs: {generated_path}; "
                        "skipping its prediction figure.",
                        file=sys.stderr,
                    )
                    continue
            setting_suffix = "_".join(f"{axis}_{best[axis]}" for axis in axes)
            output = directory / (
                f"sweep_map_optimal_prediction_{x}_vs_{y}_{setting_suffix}_rep{result['repeat']}.png"
                if setting_suffix else
                f"sweep_map_optimal_prediction_{x}_vs_{y}_rep{result['repeat']}.png"
            )
            plot_checkpoint(
                checkpoint,
                plot="both",
                results_view=results_view,
                wasserstein_method=result["wasserstein_method"],
                results_output_path=output,
            )
            paths.append(output)
    return paths


def _summarize(
    rows,
    directory,
    mapping=False,
    plot_type="2d",
    plot_axes=None,
    results_view="summary",
    include_result_plots=False,
    allow_incomplete=False,
    sample_scale="linear",
    figure_label=None,
):
    if mapping:
        axis_fields = [
            field for field in RESULT_COLUMNS
            if field not in {
                "sweep", "parameter", "value", "repeat", "seed",
                "wasserstein_distance", "potential_energy_wasserstein_distance",
                "wasserstein_method", "checkpoint",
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

        figures = _plot_map(
            summary, directory, plot_type, plot_axes, sample_scale, figure_label,
        )
        if include_result_plots and plot_type == "2d":
            figures.extend(
                _plot_optimal_predictions(
                    rows, summary, directory, plot_axes, results_view,
                    allow_incomplete=allow_incomplete,
                )
            )
        return figures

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
    with plt.rc_context({
        "font.size": 16, "axes.labelsize": 18, "axes.titlesize": 18,
        "xtick.labelsize": 14, "ytick.labelsize": 14,
    }):
        figure, axes = plt.subplots(1, 3, figsize=(18, 7), constrained_layout=True)
        for axis, (name, label) in zip(axes, labels.items()):
            points = [row for row in summary if row["sweep"] == name]
            axis.errorbar(
                [row["value"] for row in points],
                [row["mean_wasserstein"] for row in points],
                yerr=[row["std_wasserstein"] for row in points],
                marker="o", markersize=7, capsize=4,
            )
            axis.set(title=label, xlabel=label, ylabel="Wasserstein-2 distance (mean ± SD)")
            if name == "training_samples" and sample_scale == "log":
                axis.set_xscale("log")
            axis.tick_params(axis="both", pad=6)
            if len(points) > 5:
                axis.tick_params(axis="x", labelrotation=45)
            axis.grid(True, alpha=0.3)
        if figure_label:
            figure.text(
                0.995, 0.005, figure_label, ha="right", va="bottom",
                fontsize=9, color="dimgray",
            )
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)
    return [figure_path]


def _log_best_map(directory, model, method):
    with (directory / "sweep_map_summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    best = min(rows, key=lambda row: float(row["mean_wasserstein"]))
    parameters = {
        key: int(value) for key, value in best.items()
        if key not in {"repeats", "mean_wasserstein"}
    }
    return log_sweep_summary(
        directory, model, parameters, float(best["mean_wasserstein"]),
        method, int(best["repeats"]),
    )


def _write_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _read_rows(path):
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames not in (RESULT_COLUMNS, LEGACY_RESULT_COLUMNS):
            raise ValueError(f"Incompatible sweep results header: {path}")
        rows = list(reader)
        if reader.fieldnames == LEGACY_RESULT_COLUMNS:
            for row in rows:
                row["potential_energy_wasserstein_distance"] = ""
        return rows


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
    config["results_view"] = args.results_view or "summary"
    if mapping:
        config["mapping"] = "full_factorial"
        config["task_count"] = args.task_count
    return config


def _merge_map(
    directory, plot_type=None, plot_axes=None, results_view=None,
    allow_incomplete=False,
):
    config_path = directory / "sweep_map_config.json"
    if not config_path.is_file():
        raise ValueError(f"No task results found in {directory}")
    config = json.loads(config_path.read_text())
    expected = (
        len(_sample_counts(config["sample_min"], config["sample_max"],
                           config["sample_points"], config["sample_scale"]))
        * len(config["epoch_values"]) * len(config["freeze_levels"]) * config["repeats"]
    )
    task_count = int(config["task_count"])
    expected_paths = {
        directory / f"sweep_map_results_task_{index:04d}.csv"
        for index in range(task_count)
    }
    paths = sorted(directory.glob("sweep_map_results_task_*.csv"))
    unexpected_paths = set(paths) - expected_paths
    missing_paths = expected_paths - set(paths)
    if unexpected_paths:
        raise ValueError(
            "Unexpected map task result files: "
            + ", ".join(str(path) for path in sorted(unexpected_paths))
        )
    if missing_paths and not allow_incomplete:
        raise ValueError(
            f"Incomplete map results: found {len(paths)} of {task_count} task files"
        )
    rows = [row for path in paths for row in _read_rows(path)]
    keys = {
        tuple(int(row[field]) for field in ("frozen_hidden_layers", "max_samples", "epochs", "repeat"))
        for row in rows
    }
    if len(keys) != len(rows):
        raise ValueError("Duplicate map run results found across task files")
    sample_counts = _sample_counts(
        config["sample_min"], config["sample_max"],
        config["sample_points"], config["sample_scale"],
    )
    expected_keys = set(product(
        config["freeze_levels"], sample_counts, config["epoch_values"],
        range(1, config["repeats"] + 1),
    ))
    unexpected_keys = keys - expected_keys
    if unexpected_keys:
        raise ValueError(f"Map results contain {len(unexpected_keys)} unplanned runs")
    missing_keys = expected_keys - keys
    if missing_keys and not allow_incomplete:
        raise ValueError(
            f"Incomplete map results: expected {expected} unique runs, found {len(keys)}"
        )
    if not rows:
        raise ValueError("No completed map runs are available to merge")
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
        results_view=results_view or config.get("results_view", "summary"),
        include_result_plots=True,
        allow_incomplete=allow_incomplete,
        sample_scale=config.get("sample_scale", "linear"),
        figure_label=f"{config['model'].capitalize()} | {Path(config['data']).stem}",
    )
    log_path = _log_best_map(directory, config["model"], config["wasserstein_method"])
    print(f"Merged {len(rows)} runs in {directory}")
    if missing_paths or missing_keys:
        print(
            f"Partial merge: {len(rows)}/{expected} runs from "
            f"{len(paths)}/{task_count} task files; rerun merge after missing tasks finish."
        )
    print(f"Prediction log: {log_path}")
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


def _partition_runs(runs, task_count):
    """Assign runs by estimated training work while keeping shard sizes even."""
    partitions = [[] for _ in range(task_count)]
    loads = [0] * task_count
    max_runs = (len(runs) + task_count - 1) // task_count
    ordered_runs = sorted(
        enumerate(runs),
        key=lambda item: -(
            item[1][4]["max_samples"] * item[1][4]["epochs"]
        ),
    )
    for run_index, run in ordered_runs:
        available = (
            index for index, partition in enumerate(partitions)
            if len(partition) < max_runs
        )
        task_index = min(available, key=lambda index: (loads[index], index))
        partitions[task_index].append((run_index, run))
        loads[task_index] += run[4]["max_samples"] * run[4]["epochs"]
    return [
        [run for _, run in sorted(partition)]
        for partition in partitions
    ]


#input arguments for the training and evaluation run
def _arguments(
    args,
    model,
    directory,
    settings,
    tag,
    seed,
    save_checkpoint=False,
    save_generated_samples=False,
):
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
    if args.evenly_spaced:
        arguments.append("--evenly-spaced")
    if save_checkpoint:
        arguments.append("--save-checkpoint")
    if save_generated_samples:
        arguments.append("--save-generated-samples")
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
    parser.add_argument(
        "--evenly-spaced", action="store_true",
        help="Select training samples evenly across the trajectory instead of from its start.",
    )
    parser.add_argument("--sample-min", type=int, default=10_00)
    parser.add_argument("--sample-max", type=int, default=1_000_000)
    parser.add_argument("--sample-points", type=int, default=10)
    parser.add_argument("--sample-scale", choices=("linear", "log"), default="linear")
    parser.add_argument("--epoch-values", nargs="+", type=int, default=list(range(25, 251, 25)))
    parser.add_argument("--freeze-levels", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--plot-type", choices=("2d", "3d"),
        help="Save 2D maps, per-freeze sample curves, and available best-run PNGs (default), or one interactive 3D HTML plot.",
    )
    parser.add_argument(
        "--plot-axes", nargs="+", action="append",
        help="For 2D, pass an axis pair (default: samples vs. epochs); for 3D, pass a pair or triple.",
    )
    parser.add_argument(
        "--results-view", choices=RESULTS_VIEWS, default=None,
        help="Results view for each optimal 2D prediction figure (default: summary).",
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
        parser.add_argument(
            "--allow-incomplete", action="store_true",
            help="With --merge, plot completed results even when some array runs are missing.",
        )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--holdout-fraction", type=float, default=0.1,
        help=(
            "Fraction of selected training samples reserved for epoch validation "
            "(default: 10%%); Wasserstein uses a separate fixed test set."
        ),
    )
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
        help="Save every run checkpoint; default 2D maps save first-repeat checkpoints and samples.",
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
    if mapping and args.allow_incomplete and not args.merge:
        parser.error("--allow-incomplete requires --merge")
    if mapping and args.merge:
        if args.resume_dir is None:
            parser.error("--merge requires --resume-dir")
        try:
            _merge_map(
                args.resume_dir.expanduser().resolve(), args.plot_type, args.plot_axes,
                args.results_view, args.allow_incomplete,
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
        runs = _partition_runs(runs, args.task_count)[args.task_index]

    data_bundle = load_equilibrium_bundle(
        args.data,
        args.sample_max if mapping else max(args.control_samples, args.sample_max),
        diffusion_frames=0,
        trajectory=args.trajectory,
        include_diffusion=False,
        evenly_spaced=args.evenly_spaced,
    )
    _, true_samples, _, _ = data_bundle
    if true_samples.ndim != 2 or true_samples.shape[1] < 2:
        parser.error("Data must contain 2D positions for the requested trajectory")
    try:
        training_pool, wasserstein_test_data = _split_wasserstein_test_samples(
            true_samples,
        )
    except ValueError as error:
        parser.error(str(error))
    available = len(training_pool)
    data_bundle = (
        data_bundle[0], training_pool, data_bundle[2], data_bundle[3],
    )
    required_samples = args.sample_max if mapping else max(args.control_samples, args.sample_max)
    if required_samples > available:
        parser.error(
            "A requested training sample count exceeds the available trajectory "
            "after reserving the Wasserstein test set"
        )

    total = len(runs)
    output_parent = args.output_dir.expanduser().resolve() / model
    print(
        f"Planned {planned_total} runs: {len(args.freeze_levels)} freeze levels, "
        f"{len(sample_counts)} sample counts, {len(args.epoch_values)} epoch counts, "
        f"{args.repeats} repeats each."
    )
    if mapping and args.task_count > 1:
        print(f"Task {args.task_index + 1}/{args.task_count} assigned {total} runs.")
        estimated_work = sum(
            settings["max_samples"] * settings["epochs"]
            for _, _, _, _, settings in runs
        )
        print(f"Estimated training work: {estimated_work:,} sample-epochs.")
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
    save_map_plot_artifacts = mapping and (args.plot_type or "2d") == "2d"
    if args.save_checkpoints or save_map_plot_artifacts:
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
        saved_config.setdefault("results_view", "summary")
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
                    checkpoint_dir
                    if args.save_checkpoints or (save_map_plot_artifacts and repeat == 1)
                    else sweep_dir,
                    settings,
                    tag,
                    seed,
                    save_checkpoint=args.save_checkpoints
                    or (save_map_plot_artifacts and repeat == 1),
                    save_generated_samples=save_map_plot_artifacts
                    and (args.save_checkpoints or repeat == 1),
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
                    on_epoch_end=report_progress,
                    wasserstein_test_data=wasserstein_test_data,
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
                    "potential_energy_wasserstein_distance": (
                        result["potential_energy_wasserstein_distance"]
                    ),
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
                    not mapping or args.task_count > 1 or completed % 10 == 0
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
                        f"potential-energy W2="
                        f"{result['potential_energy_wasserstein_distance']}; "
                        f"run {timedelta(seconds=round(time.monotonic() - run_started))}; "
                        f"elapsed {timedelta(seconds=round(elapsed))}; ETA {remaining}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        elapsed, eta = update_status("paused")
        if rows and (not mapping or args.task_count == 1):
            _summarize(
                rows, sweep_dir, mapping, args.plot_type or "2d", args.plot_axes,
                args.results_view or "summary", sample_scale=args.sample_scale,
                figure_label=f"{model.capitalize()} | {args.data.stem}",
            )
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
        figures = _summarize(
            rows, sweep_dir, mapping, args.plot_type or "2d", args.plot_axes,
            args.results_view or "summary", include_result_plots=mapping,
            sample_scale=args.sample_scale,
            figure_label=f"{model.capitalize()} | {args.data.stem}",
        )
        if mapping:
            log_path = _log_best_map(sweep_dir, model, args.wasserstein_method)
            print(f"Prediction log: {log_path}")
        print(f"Summary: {sweep_dir / f'{prefix}_summary.csv'}")
        for figure in figures:
            print(f"Figure: {figure}")


if __name__ == "__main__":
    main()
