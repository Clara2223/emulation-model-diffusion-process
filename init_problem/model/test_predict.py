import unittest

import matplotlib.pyplot as plt
import numpy as np
import torch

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


if __name__ == "__main__":
    unittest.main()
