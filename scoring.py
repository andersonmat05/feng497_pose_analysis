"""Rule-based evaluator of one repetition (proposal Table 3).

A repetition is correct when its peak angle reaches the target and none of the
error rules fire. ``Rules`` holds the thresholds; the defaults are the
proposal's initial values, and ``tune_rules`` adjusts them on training data
(coordinate search maximising balanced accuracy). Evaluation must hold out
whole subjects (``leave_one_subject_out``) so that a person's repetitions are
never in both the tuning and the test set.
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np

from features import TARGET_PEAK

OFF = math.inf   # threshold value that disables a rule


@dataclass(frozen=True)
class Rules:
  target_peak: float = 150.0        # incomplete range: peak angle < target
  max_trunk_lean: float = 10.0      # trunk inclination change > 10°
  max_elevation: float = 0.10       # shoulder rise > 10 % of trunk length
  min_elbow: float = 150.0          # elbow angle < 150°
  min_duration: float = 2.0         # repetition shorter than 2 s

  @classmethod
  def for_exercise(cls, exercise):
    return cls(target_peak=TARGET_PEAK.get(exercise, 150.0))


ERRORS = (
    ('incomplete_range', lambda f, r: f['peak_angle'] < r.target_peak),
    ('trunk_lean', lambda f, r: f['trunk_lean_change'] > r.max_trunk_lean),
    ('shoulder_elevation', lambda f, r: f['shoulder_elevation'] > r.max_elevation),
    ('elbow_flexion', lambda f, r: f['elbow_min'] < r.min_elbow),
    ('excessive_speed', lambda f, r: f['duration_s'] < r.min_duration),
)


def evaluate(features, rules):
  """Return (correct, error_types, score 0–100) for one repetition."""
  errors = [name for name, fires in ERRORS if fires(features, rules)]
  if math.isfinite(rules.target_peak) and rules.target_peak > 0:
    range_part = min(1.0, features['peak_angle'] / rules.target_peak)
  else:
    range_part = 1.0
  compensation = sum(1 for error in errors if error != 'incomplete_range')
  score = max(0.0, 100.0 * range_part - 20.0 * compensation)
  return not errors, errors, round(score, 1)


def metrics(labels, predictions):
  """Accuracy, precision/recall/F1 for detecting *incorrect* reps, and Cohen's kappa."""
  labels = np.asarray(labels, dtype=bool)          # True = correct
  predictions = np.asarray(predictions, dtype=bool)
  tp = int(np.sum(~labels & ~predictions))         # incorrect detected
  tn = int(np.sum(labels & predictions))
  fp = int(np.sum(labels & ~predictions))
  fn = int(np.sum(~labels & predictions))
  total = tp + tn + fp + fn
  accuracy = (tp + tn) / total if total else float('nan')
  precision = tp / (tp + fp) if tp + fp else 0.0
  recall = tp / (tp + fn) if tp + fn else 0.0
  f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
  specificity = tn / (tn + fp) if tn + fp else 0.0
  expected = (((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / total ** 2) if total else 0
  kappa = (accuracy - expected) / (1 - expected) if expected != 1 else 0.0
  return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
          'balanced_accuracy': (recall + specificity) / 2, 'kappa': kappa,
          'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}


SEARCH_SPACE = {
    'target_peak': [OFF * -1] + list(np.arange(20, 181, 2.5)),
    'max_trunk_lean': list(np.arange(2, 40.1, 1.0)) + [OFF],
    'max_elevation': list(np.arange(0.01, 0.40, 0.01)) + [OFF],
    'min_elbow': [-OFF] + list(np.arange(90, 179, 2.0)),
    'min_duration': [-OFF] + list(np.arange(0.3, 4.01, 0.1)),
}


def tune_rules(feature_rows, labels, start, rounds=4):
  """Coordinate search over thresholds maximising balanced accuracy.

  ``-inf``/``inf`` values switch a rule off, so a rule that does not help is
  dropped. Ties keep the value closest to the starting (proposal) threshold.
  """
  def score(rules):
    predictions = [evaluate(row, rules)[0] for row in feature_rows]
    return metrics(labels, predictions)['balanced_accuracy']

  # Two starts: the given thresholds, and only the range rule switched on. The
  # second escapes the plateau where several strict rules all fire at once.
  range_only = Rules(target_peak=start.target_peak, max_trunk_lean=OFF, max_elevation=OFF,
                     min_elbow=-OFF, min_duration=-OFF)
  results = [_coordinate_search(score, initial, start, rounds) for initial in (start, range_only)]
  return max(results, key=lambda result: result[1])


def _coordinate_search(score, initial, start, rounds):
  best, best_score = initial, score(initial)
  for _ in range(rounds):
    improved = False
    for name, candidates in SEARCH_SPACE.items():
      origin = getattr(start, name)
      ranked = sorted(candidates, key=lambda value: (abs(value - origin)
                                                     if math.isfinite(value) else 1e9))
      for value in ranked:
        trial = replace(best, **{name: float(value)})
        trial_score = score(trial)
        if trial_score > best_score + 1e-9:
          best, best_score, improved = trial, trial_score, True
    if not improved:
      break
  return best, best_score


def leave_one_subject_out(feature_rows, labels, subjects, start):
  """Tune on all other subjects, predict the held-out one. Returns predictions and rules."""
  subjects = np.asarray(subjects)
  predictions = [None] * len(feature_rows)
  fold_rules = {}
  for subject in sorted(set(subjects.tolist())):
    train = [i for i, s in enumerate(subjects) if s != subject]
    rules, _ = tune_rules([feature_rows[i] for i in train], [labels[i] for i in train], start)
    fold_rules[subject] = rules
    for i, s in enumerate(subjects):
      if s == subject:
        predictions[i] = evaluate(feature_rows[i], rules)[0]
  return predictions, fold_rules
