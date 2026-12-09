import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .sweep import RESULT_COLUMNS, _merge_map, _partition_runs, _sample_counts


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
