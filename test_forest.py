import unittest

import numpy as np

from forest import RandomForest, leave_one_subject_out_forest


class ForestTests(unittest.TestCase):
  def test_learns_a_threshold_and_an_interaction(self):
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, (300, 4))
    y = (x[:, 0] > 0.6) | ((x[:, 1] > 0.5) & (x[:, 2] < 0.3))
    forest = RandomForest(n_trees=60, seed=2).fit(x[:200], y[:200])
    self.assertGreater(np.mean(forest.predict(x[200:]) == y[200:]), 0.9)
    # The noise feature matters least.
    self.assertEqual(int(np.argmin(forest.feature_importances_)), 3)

  def test_missing_values_and_one_class_folds(self):
    x = np.array([[1.0, np.nan], [2.0, 1.0], [8.0, 1.0], [9.0, np.nan]] * 5)
    y = np.array([True, True, False, False] * 5)
    forest = RandomForest(n_trees=20).fit(x, y)
    self.assertEqual(forest.predict([[1.5, np.nan], [8.5, 0.0]]).tolist(), [True, False])
    predictions, importances = leave_one_subject_out_forest(
        x, y, np.repeat(np.arange(5), 4), n_trees=20)
    self.assertEqual(predictions, y.tolist())
    self.assertEqual(len(importances), 2)


if __name__ == '__main__':
  unittest.main()
