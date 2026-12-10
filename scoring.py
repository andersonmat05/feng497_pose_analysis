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

from features import TARGET_PEAK, TARGET_PLANE

OFF = math.inf   # threshold value that disables a rule


@dataclass(frozen=True)
class Rules:
  target_peak: float = 150.0        # incomplete range: peak angle < target
  max_trunk_lean: float = 10.0      # trunk inclination change > 10°
  max_elevation: float = 0.10       # shoulder rise > 10 % of trunk length
  min_elbow: float = 150.0          # elbow angle < 150°
  min_duration: float = 2.0         # repetition shorter than 2 s
  # Not in Table 3 (off by default): the arm leaves the exercise's plane of
  # elevation by more than this many degrees, e.g. abduction done in front.
  target_plane: float = 0.0
  max_plane_deviation: float = OFF

  @classmethod
  def for_exercise(cls, exercise):
    return cls(target_peak=TARGET_PEAK.get(exercise, 150.0),
               target_plane=TARGET_PLANE.get(exercise, 0.0))


def plane_deviation(features, rules):
  """Absolute difference between the measured and expected plane of elevation (degrees)."""
  value = features.get('plane_angle', float('nan'))
  return abs((value - rules.target_plane + 180.0) % 360.0 - 180.0)


ERRORS = (
    ('incomplete_range', lambda f, r: f['peak_angle'] < r.target_peak),
    ('trunk_lean', lambda f, r: f['trunk_lean_change'] > r.max_trunk_lean),
    ('shoulder_elevation', lambda f, r: f['shoulder_elevation'] > r.max_elevation),
    ('elbow_flexion', lambda f, r: f['elbow_min'] < r.min_elbow),
    ('excessive_speed', lambda f, r: f['duration_s'] < r.min_duration),
    ('wrong_plane', lambda f, r: plane_deviation(f, r) > r.max_plane_deviation),
)
# The threshold that switches each error rule off when it is ±inf.
ERROR_THRESHOLDS = {'incomplete_range': 'target_peak', 'trunk_lean': 'max_trunk_lean',
                    'shoulder_elevation': 'max_elevation', 'elbow_flexion': 'min_elbow',
                    'excessive_speed': 'min_duration', 'wrong_plane': 'max_plane_deviation'}


def active_errors(rules):
  """The (name, rule) pairs of ERRORS that these thresholds do not switch off."""
  return [(name, fires) for name, fires in ERRORS
          if math.isfinite(getattr(rules, ERROR_THRESHOLDS[name]))]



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
# Optional extra rule, searched only when asked for (see Rules.max_plane_deviation).
PLANE_SEARCH_SPACE = {**SEARCH_SPACE,
                      'max_plane_deviation': list(np.arange(5.0, 60.1, 2.5)) + [OFF]}


def tune_rules(feature_rows, labels, start, rounds=4, search_space=None):
  """Coordinate search over thresholds maximising balanced accuracy.

  ``-inf``/``inf`` values switch a rule off, so a rule that does not help is
  dropped. Ties keep the value closest to the starting (proposal) threshold.
  """
  def score(rules):
    predictions = [evaluate(row, rules)[0] for row in feature_rows]
    return metrics(labels, predictions)['balanced_accuracy']

  # Three starts: the given thresholds; only the range rule switched on; and the
  # single best rule on its own. The last two escape plateaus where one rule
  # already flags most repetitions, so switching on a second rule never helps
  # by itself.
  search_space = search_space or SEARCH_SPACE
  none = replace(start, target_peak=-OFF, max_trunk_lean=OFF, max_elevation=OFF,
                 min_elbow=-OFF, min_duration=-OFF, max_plane_deviation=OFF)
  range_only = replace(none, target_peak=start.target_peak)
  starts = (start, range_only, _best_single_rule(score, none, search_space))
  results = [_coordinate_search(score, initial, start, rounds, search_space)
             for initial in starts]
  return max(results, key=lambda result: result[1])


def _best_single_rule(score, none, search_space):
  best, best_score = none, score(none)
  for name, candidates in search_space.items():
    for value in candidates:
      trial = replace(none, **{name: float(value)})
      trial_score = score(trial)
      if trial_score > best_score + 1e-9:
        best, best_score = trial, trial_score
  return best


def _coordinate_search(score, initial, start, rounds, search_space):
  best, best_score = initial, score(initial)
  for _ in range(rounds):
    improved = False
    for name, candidates in search_space.items():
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


def leave_one_subject_out(feature_rows, labels, subjects, start, search_space=None):
  """Tune on all other subjects, predict the held-out one. Returns predictions and rules."""
  subjects = np.asarray(subjects)
  predictions = [None] * len(feature_rows)
  fold_rules = {}
  for subject in sorted(set(subjects.tolist())):
    train = [i for i, s in enumerate(subjects) if s != subject]
    rules, _ = tune_rules([feature_rows[i] for i in train], [labels[i] for i in train], start,
                          search_space=search_space)
    fold_rules[subject] = rules
    for i, s in enumerate(subjects):
      if s == subject:
        predictions[i] = evaluate(feature_rows[i], rules)[0]
  return predictions, fold_rules


def per_error_metrics(true_errors, found_errors, names=None):
  """Detection quality for each error type separately (proposal: per-error kappa).

  ``true_errors`` and ``found_errors`` hold, for each repetition, the error
  types that were really present (e.g. the instruction given in a pilot
  recording; empty for a correct repetition) and the ones ``evaluate``
  reported. For each type, "positive" means the repetition has that error.
  Returns {type: metrics dict as in ``metrics``}.
  """
  if len(true_errors) != len(found_errors):
    raise ValueError('one entry per repetition is needed in both lists')
  names = names or [name for name, _ in ERRORS]
  result = {}
  for name in names:
    # metrics() treats False as the positive class ("incorrect").
    has = [name not in set(errors) for errors in true_errors]
    flagged = [name not in set(errors) for errors in found_errors]
    result[name] = metrics(has, flagged)
  return result
