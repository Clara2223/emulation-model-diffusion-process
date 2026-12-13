import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .sweep import (
    RESULT_COLUMNS,
    _merge_map,
    _partition_runs,
    _plot_optimal_predictions,
    _plot_sample_curves,
    _sample_counts,
    _sample_count_tick,
    _split_wasserstein_test_samples,
    _summarize,
)


class SweepPlotTests(unittest.TestCase):
    def test_optimal_map_checkpoint_plots_results_and_loss(self):
        summary = [{
            "frozen_hidden_layers": 2,
            "max_samples": 1_000,
            "epochs": 50,
            "repeats": 1,
            "mean_wasserstein": 0.25,
        }]
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            checkpoint = directory / "run_checkpoint.pt"
            checkpoint.touch()
            np.savez(
                directory / "run_generated.npz",
                wasserstein_validation=[],
                wasserstein_generated=[],
                wasserstein_distance_value=0.25,
                wasserstein_method="sliced",
            )
            rows = [{
                "frozen_hidden_layers": 2,
                "max_samples": 1_000,
                "epochs": 50,
                "repeat": 1,
                "checkpoint": str(checkpoint),
                "wasserstein_method": "sliced",
            }]

            with patch("model.sweep.plot_checkpoint") as plot_checkpoint:
                paths = _plot_optimal_predictions(
                    rows, summary, directory, None, "summary",
                )

        plot_checkpoint.assert_called_once()
        self.assertEqual(plot_checkpoint.call_args.kwargs["plot"], "both")
        self.assertEqual(paths, [plot_checkpoint.call_args.kwargs["results_output_path"]])

    def test_sample_curve_displays_model_and_data_name(self):
        summary = [
            {
                "frozen_hidden_layers": 0,
                "max_samples": samples,
                "epochs": 25,
                "mean_wasserstein": 0.5,
            }
            for samples in (1_000, 10_000)
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch("matplotlib.axes.Axes.text", autospec=True) as add_text:
                _plot_sample_curves(
                    summary, Path(temporary_directory),
                    {"max_samples": "Training samples"},
                    figure_label="Flow | data",
                )

        self.assertEqual(add_text.call_args.args[3], "Flow | data")

    def test_trend_figure_displays_model_and_data_name(self):
        rows = [
            {"sweep": "training_samples", "value": 1_000, "wasserstein_distance": 0.5},
            {"sweep": "training_samples", "value": 10_000, "wasserstein_distance": 0.4},
            {"sweep": "frozen_layers", "value": 0, "wasserstein_distance": 0.3},
            {"sweep": "epochs", "value": 25, "wasserstein_distance": 0.2},
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch("matplotlib.figure.Figure.text", autospec=True) as add_text:
                _summarize(
                    rows, Path(temporary_directory),
                    figure_label="Diffusion | data",
                )

        self.assertEqual(add_text.call_args.args[3], "Diffusion | data")

    def test_wasserstein_test_samples_are_fixed_and_excluded_from_training_pool(self):
        samples = np.column_stack((
            np.arange(2_500),
            -np.arange(2_500),
        ))

        training_pool, test_samples = _split_wasserstein_test_samples(samples)

        expected_indices = np.arange(1_000) * len(samples) // 1_000
        self.assertEqual(len(test_samples), 1_000)
        np.testing.assert_array_equal(test_samples, samples[expected_indices])
        self.assertFalse(np.isin(test_samples[:, 0], training_pool[:, 0]).any())

    def test_wasserstein_test_samples_require_at_least_1000_points(self):
        samples = np.zeros((999, 2))
        with self.assertRaisesRegex(ValueError, "at least 1000"):
            _split_wasserstein_test_samples(samples)

    def test_sample_curve_preserves_colors_and_uses_distinct_line_styles(self):
        summary = [
            {
                "frozen_hidden_layers": 0,
                "max_samples": samples,
                "epochs": epochs,
                "mean_wasserstein": 0.5,
            }
            for epochs in range(25, 251, 25)
            for samples in (1_000, 10_000)
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch("matplotlib.axes.Axes.plot", autospec=True) as plot:
                _plot_sample_curves(
                    summary, Path(temporary_directory),
                    {"max_samples": "Training samples"},
                )

        styles = [
            call.kwargs["linestyle"]
            for call in plot.call_args_list
        ]
        self.assertEqual(len(styles), 10)
        self.assertEqual(len(set(styles)), len(styles))
        self.assertTrue(all("color" not in call.kwargs for call in plot.call_args_list))

    def test_sample_count_tick_uses_three_significant_digits(self):
        self.assertEqual(_sample_count_tick(1_100, None), "1.1")
        self.assertEqual(_sample_count_tick(203_000, None), "203")

    def test_sample_curve_uses_requested_sample_scale(self):
        summary = [
            {
                "frozen_hidden_layers": 0,
                "max_samples": samples,
                "epochs": 25,
                "mean_wasserstein": 0.5,
            }
            for samples in (1_000, 10_000)
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch("matplotlib.axes.Axes.set_xscale", autospec=True) as set_xscale:
                _plot_sample_curves(
                    summary, Path(temporary_directory),
                    {"max_samples": "Training samples"}, "log",
                )
                self.assertEqual(set_xscale.call_count, 1)
                self.assertEqual(set_xscale.call_args.args[1], "log")

            with patch("matplotlib.axes.Axes.set_xscale", autospec=True) as set_xscale:
                _plot_sample_curves(
                    summary, Path(temporary_directory),
                    {"max_samples": "Training samples"}, "linear",
                )
                set_xscale.assert_not_called()

    def test_standard_trend_uses_log_scale_only_for_training_samples(self):
        rows = [
            {"sweep": "training_samples", "value": 1_000, "wasserstein_distance": 0.5},
            {"sweep": "training_samples", "value": 10_000, "wasserstein_distance": 0.4},
            {"sweep": "frozen_layers", "value": 0, "wasserstein_distance": 0.3},
            {"sweep": "epochs", "value": 25, "wasserstein_distance": 0.2},
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch("matplotlib.axes.Axes.set_xscale", autospec=True) as set_xscale:
                _summarize(rows, Path(temporary_directory), sample_scale="log")
                self.assertEqual(set_xscale.call_count, 1)
                self.assertEqual(set_xscale.call_args.args[1], "log")

            with patch("matplotlib.axes.Axes.set_xscale", autospec=True) as set_xscale:
                _summarize(rows, Path(temporary_directory), sample_scale="linear")
                set_xscale.assert_not_called()


class SweepPartitionTests(unittest.TestCase):
    def test_partitions_runs_evenly_and_balances_estimated_work(self):
        sample_counts = _sample_counts(1_000, 1_000_000, 10, "log")
        runs = [
            (
                "map", "combination", 0, repeat,
                {
                    "frozen_hidden_layers": frozen,
                    "max_samples": samples,
                    "epochs": epochs,
                },
            )
            for frozen in range(3)
            for samples in sample_counts
            for epochs in (25, 75, 125, 175, 225)
            for repeat in range(1, 4)
        ]

        partitions = _partition_runs(runs, 50)

        self.assertEqual([len(partition) for partition in partitions], [9] * 50)
        self.assertCountEqual(
            [run for partition in partitions for run in partition], runs,
        )
        loads = [
            sum(settings["max_samples"] * settings["epochs"]
                for _, _, _, _, settings in partition)
            for partition in partitions
        ]
        self.assertLess((max(loads) - min(loads)) / min(loads), 0.1)


class SweepMergeTests(unittest.TestCase):
    def test_partial_merge_is_opt_in_and_omits_missing_runs(self):
        config = {
            "sample_min": 1_000,
            "sample_max": 2_000,
            "sample_points": 2,
            "sample_scale": "linear",
            "epoch_values": [25],
            "freeze_levels": [0],
            "repeats": 1,
            "task_count": 2,
            "model": "flow",
            "wasserstein_method": "sliced",
        }
        row = {
            "sweep": "map",
            "parameter": "combination",
            "value": 0,
            "repeat": 1,
            "seed": 2026,
            "frozen_hidden_layers": 0,
            "max_samples": 1_000,
            "epochs": 25,
            "wasserstein_distance": 0.5,
            "potential_energy_wasserstein_distance": 0.4,
            "wasserstein_method": "sliced",
            "checkpoint": "",
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "sweep_map_config.json").write_text(json.dumps(config))
            with (directory / "sweep_map_results_task_0000.csv").open(
                "w", newline="",
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS)
                writer.writeheader()
                writer.writerow(row)

            with self.assertRaisesRegex(ValueError, "Incomplete"):
                _merge_map(directory)

            with patch("model.sweep._log_best_map", return_value="log"):
                _merge_map(directory, allow_incomplete=True)

            with (directory / "sweep_map_results.csv").open(newline="") as stream:
                merged_rows = list(csv.DictReader(stream))
            self.assertEqual(len(merged_rows), 1)
            self.assertEqual(int(merged_rows[0]["max_samples"]), 1_000)
            self.assertTrue(
                (directory / "sweep_map_max_samples_vs_epochs_frozen_hidden_layers_0.png")
                .is_file()
            )


if __name__ == "__main__":
    unittest.main()
