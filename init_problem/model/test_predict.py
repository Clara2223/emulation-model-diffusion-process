import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import torch

from . import predict
from .data import evenly_spaced_indices, holdout_count
from .model_2D import SIGMA_MAX, SIGMA_MIN
from .predict import _plot_conditional_3d_field, _plot_learned_field


class RecordingFieldModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.condition = None

    def forward(self, points, condition, extra_condition=None):
        self.condition = condition.detach().cpu().numpy()
        return torch.zeros_like(points) + self.anchor


class LearnedFieldPlotTests(unittest.TestCase):
    def _plot(self, model_type, field_tau=None):
        model = RecordingFieldModel()
        figure, axis = plt.subplots()
        _plot_learned_field(
            axis,
            model,
            model_type,
            np.asarray([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.ones(2, dtype=np.float32),
            "double-well",
            0.0,
            0.25,
            32,
            3.0,
            -3.5,
            3.5,
            field_tau=field_tau,
        )
        return figure, axis, model

    def test_flow_field_uses_tau_half_with_finite_target(self):
        figure, axis, model = self._plot("flow")
        try:
            np.testing.assert_array_equal(
                model.condition,
                np.full_like(model.condition, 0.5),
            )
            legend_labels = [text.get_text() for text in axis.get_legend().get_texts()]
            self.assertEqual(legend_labels[0], "Learned velocity ($\\tau=0.5$)")
            self.assertTrue(
                any(label.startswith("Analytical flow target") for label in legend_labels)
            )
            self.assertTrue(
                any(label.startswith("Difference magnitude") for label in legend_labels)
            )
        finally:
            plt.close(figure)

    def test_diffusion_field_uses_minimum_noise_scale(self):
        figure, _, model = self._plot("diffusion")
        try:
            np.testing.assert_array_equal(
                model.condition,
                np.full_like(model.condition, SIGMA_MIN),
            )
        finally:
            plt.close(figure)

    def test_selected_tau_maps_to_diffusion_noise_schedule(self):
        field_tau = 0.4
        figure, _, model = self._plot("diffusion", field_tau=field_tau)
        try:
            expected_sigma = SIGMA_MIN * (SIGMA_MAX / SIGMA_MIN) ** field_tau
            np.testing.assert_allclose(
                model.condition,
                np.full_like(model.condition, expected_sigma),
            )
        finally:
            plt.close(figure)

    def test_selected_tau_is_used_by_conditional_3d_flow_field(self):
        field_tau = 0.8
        model = RecordingFieldModel()
        figure, axis = plt.subplots()
        try:
            _plot_conditional_3d_field(
                axis,
                model,
                "flow",
                {
                    "state_dim": 2,
                    "condition_dim": 0,
                    "state_mean": np.zeros(2),
                    "state_std": np.ones(2),
                },
                "double-well",
                0.0,
                0.25,
                32,
                3.0,
                -3.5,
                3.5,
                -2.0,
                2.0,
                0.0,
                np.zeros(2),
                field_tau=field_tau,
            )
            np.testing.assert_array_equal(
                model.condition,
                np.full_like(model.condition, field_tau),
            )
        finally:
            plt.close(figure)

    def test_flow_endpoint_omits_undefined_target(self):
        figure, axis, _ = self._plot("flow", field_tau=1.0)
        try:
            legend_labels = [text.get_text() for text in axis.get_legend().get_texts()]
            self.assertEqual(legend_labels, ["Learned velocity ($\\tau=1$)"])
            self.assertTrue(
                any("analytical flow target is undefined" in text.get_text()
                    for text in axis.texts)
            )
        finally:
            plt.close(figure)


class CheckpointWassersteinSelectionTests(unittest.TestCase):
    def _run_comparison(self, wasserstein_samples=None):
        checkpoint_path = Path(__file__).parent / "w2-selection-test_checkpoint.pt"
        generated_path = checkpoint_path.with_name("w2-selection-test_generated.npz")
        data_path = checkpoint_path.with_name("w2-selection-test-data.npz")
        total = 2000
        true_samples = np.column_stack((
            np.arange(total, dtype=np.float64),
            np.arange(total, dtype=np.float64) ** 2,
        ))
        generated = np.asarray([[0.0, 0.0], [1.0, 1.0]])
        settings = {
            "model": "flow",
            "mean": [0.0, 0.0],
            "std": [1.0, 1.0],
            "max_samples": total,
            "diffusion_frames": total,
            "trajectory": 1,
            "holdout_fraction": 0.2,
            "seed": 17,
        }

        class Archive(dict):
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        cached_samples = true_samples[::5]
        cached_archive = Archive(
            generated=generated,
            wasserstein_validation=cached_samples,
            wasserstein_generated=generated,
            wasserstein_distance_value=np.asarray(99.0),
            wasserstein_method=np.asarray("sliced"),
        )
        data_archive = Archive(md_time=np.arange(total, dtype=np.float64))
        original_exists = Path.exists

        def path_exists(path):
            return path == generated_path or original_exists(path)

        def load_archive(path, *args, **kwargs):
            return cached_archive if Path(path) == generated_path else data_archive

        with (
            patch(
                "init_problem.model.checkpoint.load_training_checkpoint",
                return_value={"model_state_dict": {}},
            ),
            patch(
                "init_problem.model.checkpoint.checkpoint_settings",
                return_value=settings,
            ),
            patch(
                "init_problem.model.checkpoint.resolve_checkpoint_data",
                return_value=data_path,
            ),
            patch(
                "init_problem.model.model_2D.FlowModel",
            ) as flow_model_class,
            patch(
                "init_problem.model.predict.load_equilibrium_bundle",
                return_value=(None, true_samples, None, None),
            ),
            patch(
                "init_problem.model.predict.get_potential_settings",
                return_value=("double-well", 0.0, 0.25, 3.0),
            ),
            patch(
                "init_problem.model.predict.get_chain_geometry",
                return_value=(32.0, 8),
            ),
            patch("init_problem.model.predict.np.load", side_effect=load_archive),
            patch("init_problem.model.predict.sample_flow", return_value=generated),
            patch("init_problem.model.predict.calculate_potential_energy_wasserstein",
                  return_value=0.5) as potential_wasserstein,
            patch("init_problem.model.predict.calculate_wasserstein_comparison",
                  side_effect=lambda samples, generated_samples, **kwargs: (
                      0.25, samples.copy(), generated_samples.copy(),
                  )) as compare_wasserstein,
            patch("init_problem.model.predict.plot_results") as plot_results,
            patch("init_problem.model.predict.np.savez_compressed"),
            patch.object(Path, "exists", autospec=True, side_effect=path_exists),
        ):
            model = flow_model_class.return_value
            model.to.return_value = model
            if wasserstein_samples is None:
                predict.plot_checkpoint(checkpoint_path, plot="results")
            else:
                predict.plot_checkpoint(
                    checkpoint_path,
                    plot="results",
                    wasserstein_samples=wasserstein_samples,
                )

        return (
            true_samples,
            compare_wasserstein.call_args.args[0],
            potential_wasserstein.call_args.args[0],
            plot_results.call_args.kwargs["validation_samples"],
        )

    def test_default_selects_1000_evenly_spaced_full_archive_samples(self):
        total = 2000
        true_samples, compared_samples, potential_validation, plotted_validation = (
            self._run_comparison()
        )
        expected_indices = evenly_spaced_indices(total, 1000)
        self.assertEqual(len(compared_samples), 1000)
        np.testing.assert_array_equal(compared_samples, true_samples[expected_indices])

        holdout_indices = evenly_spaced_indices(
            total, holdout_count(total, 0.2),
        )
        holdout_indices = np.random.default_rng(17).permutation(holdout_indices)
        expected_validation = true_samples[holdout_indices]
        np.testing.assert_array_equal(potential_validation, expected_validation)
        np.testing.assert_array_equal(plotted_validation, expected_validation)

    def test_custom_count_selects_evenly_spaced_full_archive_samples(self):
        total = 2000
        true_samples, compared_samples, _, _ = self._run_comparison(
            wasserstein_samples=7,
        )
        expected_indices = evenly_spaced_indices(total, 7)
        self.assertEqual(len(compared_samples), 7)
        np.testing.assert_array_equal(compared_samples, true_samples[expected_indices])

    def test_custom_count_is_capped_at_archive_size(self):
        total = 2000
        true_samples, compared_samples, _, _ = self._run_comparison(
            wasserstein_samples=3000,
        )
        self.assertEqual(len(compared_samples), total)
        np.testing.assert_array_equal(compared_samples, true_samples)

    def test_cli_passes_default_and_custom_sample_counts(self):
        for extra_args, expected_count in (([], 1000), (["--wasserstein-samples", "13"], 13)):
            with self.subTest(extra_args=extra_args):
                with (
                    patch.object(sys, "argv", [
                        "predict", "--checkpoint", "checkpoint.pt", "--plot", "results",
                        *extra_args,
                    ]),
                    patch("init_problem.model.predict.plot_checkpoint") as plot_checkpoint,
                ):
                    predict.main()
                self.assertEqual(
                    plot_checkpoint.call_args.kwargs["wasserstein_samples"],
                    expected_count,
                )

    def test_cli_rejects_nonpositive_sample_count(self):
        with (
            patch.object(sys, "argv", [
                "predict", "--checkpoint", "checkpoint.pt", "--plot", "results",
                "--wasserstein-samples", "0",
            ]),
            patch("init_problem.model.predict.plot_checkpoint") as plot_checkpoint,
            self.assertRaises(SystemExit),
        ):
            predict.main()
        plot_checkpoint.assert_not_called()


if __name__ == "__main__":
    unittest.main()
