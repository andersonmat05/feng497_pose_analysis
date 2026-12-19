"""Small Random Forest classifier (NumPy only) for the proposal's ML comparison.

The proposal compares the rule-based evaluator with a Random Forest trained
on the same features. The data sets here are small (at most a few hundred
repetitions, about ten features), so a plain implementation is fast enough
and avoids a new dependency. Gini splits, bootstrap samples, √(features)
candidates per split; missing values are replaced by the training median.
"""
import numpy as np


class _Tree:
  def __init__(self, max_depth, min_leaf, n_candidates, rng):
    self.max_depth = max_depth
    self.min_leaf = min_leaf
    self.n_candidates = n_candidates
    self.rng = rng
    self.nodes = []          # (feature, threshold, left, right) or (-1, probability, -, -)
    self.importance = None

  def fit(self, x, y):
    self.importance = np.zeros(x.shape[1])
    self._grow(x, y, 0)
    return self

  def _leaf(self, y):
    self.nodes.append((-1, float(np.mean(y)), -1, -1))
    return len(self.nodes) - 1

  def _grow(self, x, y, depth):
    if depth >= self.max_depth or len(y) < 2 * self.min_leaf or y.min() == y.max():
      return self._leaf(y)
    best = None
    parent = len(y) * _gini(y)
    for feature in self.rng.choice(x.shape[1], self.n_candidates, replace=False):
      order = np.argsort(x[:, feature], kind='stable')
      values, labels = x[order, feature], y[order]
      left_n = np.arange(1, len(y))
      left_p = np.cumsum(labels)[:-1]
      right_n = len(y) - left_n
      right_p = labels.sum() - left_p
      impurity = (left_n * _gini_from(left_p, left_n) + right_n * _gini_from(right_p, right_n))
      valid = ((values[:-1] != values[1:]) & (left_n >= self.min_leaf)
               & (right_n >= self.min_leaf))
      if not valid.any():
        continue
      impurity = np.where(valid, impurity, np.inf)
      i = int(np.argmin(impurity))
      if best is None or impurity[i] < best[0]:
        best = (float(impurity[i]), int(feature), 0.5 * (values[i] + values[i + 1]))
    if best is None or best[0] >= parent:
      return self._leaf(y)
    impurity, feature, threshold = best
    self.importance[feature] += parent - impurity
    index = len(self.nodes)
    self.nodes.append(None)
    mask = x[:, feature] <= threshold
    left = self._grow(x[mask], y[mask], depth + 1)
    right = self._grow(x[~mask], y[~mask], depth + 1)
    self.nodes[index] = (feature, threshold, left, right)
    return index

  def predict_proba(self, x):
    out = np.empty(len(x))
    for row, sample in enumerate(x):
      node = self.nodes[0]
      while node[0] >= 0:
        node = self.nodes[node[2] if sample[node[0]] <= node[1] else node[3]]
      out[row] = node[1]
    return out


def _gini(y):
  p = float(np.mean(y))
  return 2 * p * (1 - p)


def _gini_from(positives, count):
  p = positives / count
  return 2 * p * (1 - p)


class RandomForest:
  """Binary classifier: ``fit(x, y)`` with y in {0, 1}, ``predict(x)`` → bool array."""

  def __init__(self, n_trees=200, max_depth=6, min_leaf=2, seed=0):
    self.n_trees = n_trees
    self.max_depth = max_depth
    self.min_leaf = min_leaf
    self.seed = seed

  def fit(self, x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    self.fill = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
    self.fill = np.where(np.isfinite(self.fill), self.fill, 0.0)
    x = self._clean(x)
    rng = np.random.default_rng(self.seed)
    candidates = max(1, int(round(np.sqrt(x.shape[1]))))
    self.trees = []
    for _ in range(self.n_trees):
      sample = rng.integers(0, len(y), len(y))
      tree = _Tree(self.max_depth, self.min_leaf, candidates, rng)
      self.trees.append(tree.fit(x[sample], y[sample]))
    total = sum(tree.importance for tree in self.trees)
    self.feature_importances_ = total / total.sum() if total.sum() > 0 else total
    return self

  def _clean(self, x):
    x = np.array(x, dtype=float)
    missing = ~np.isfinite(x)
    x[missing] = np.broadcast_to(self.fill, x.shape)[missing]
    return x

  def predict_proba(self, x):
    x = self._clean(x)
    return np.mean([tree.predict_proba(x) for tree in self.trees], axis=0)

  def predict(self, x):
    return self.predict_proba(x) >= 0.5


def leave_one_subject_out_forest(x, labels, subjects, **forest_args):
  """Predictions (True = correct) with each subject held out, and mean feature importances."""
  x = np.asarray(x, dtype=float)
  labels = np.asarray(labels, dtype=bool)
  subjects = np.asarray(subjects)
  predictions = np.zeros(len(labels), dtype=bool)
  importances = []
  for subject in np.unique(subjects):
    test = subjects == subject
    train = ~test
    if labels[train].min() == labels[train].max():
      predictions[test] = labels[train][0]
      continue
    forest = RandomForest(**forest_args).fit(x[train], labels[train])
    predictions[test] = forest.predict(x[test])
    importances.append(forest.feature_importances_)
  return predictions.tolist(), np.mean(importances, axis=0) if importances else None
