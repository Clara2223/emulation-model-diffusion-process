import unittest

from .data import (
    holdout_count,
    sample_selection_indices,
    training_validation_indices,
)


class SampleSelectionTests(unittest.TestCase):
    def test_default_selects_initial_contiguous_samples(self):
        indices = sample_selection_indices(10, 4)
        self.assertEqual(indices.tolist(), [0, 1, 2, 3])

    def test_evenly_spaced_selection_spans_available_samples(self):
        indices = sample_selection_indices(10, 4, evenly_spaced=True)
        self.assertEqual(indices.tolist(), [0, 2, 5, 7])

    def test_validation_is_evenly_spaced_inside_selected_window(self):
        training, validation = training_validation_indices(10, 3)
        self.assertEqual(validation.tolist(), [0, 3, 6])
        self.assertEqual(training.tolist(), [1, 2, 4, 5, 7, 8, 9])

    def test_single_validation_sample_is_centered_in_window(self):
        _, validation = training_validation_indices(10, 1)
        self.assertEqual(validation.tolist(), [5])

    def test_holdout_uses_ten_percent_fraction(self):
        self.assertEqual(holdout_count(100_000, 0.1), 10_000)

    def test_holdout_is_clamped_to_leave_two_training_samples(self):
        self.assertEqual(holdout_count(10, 0.1), 1)
        self.assertEqual(holdout_count(3, 0.1), 1)
        self.assertEqual(holdout_count(2, 0.1), 0)

    def test_validation_indices_are_evenly_spaced_then_deterministically_shuffled(self):
        _, validation_a = training_validation_indices(10, 3, shuffle=True, seed=2026)
        _, validation_b = training_validation_indices(10, 3, shuffle=True, seed=2026)
        self.assertEqual(validation_a.tolist(), validation_b.tolist())
        self.assertEqual(set(validation_a.tolist()), {0, 3, 6})


if __name__ == "__main__":
    unittest.main()
