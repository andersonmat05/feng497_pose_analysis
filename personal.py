"""Person-specific rules: compare each repetition with the person's own reference.

The proposal's thresholds are the same for everyone (θ ≥ 150°, trunk lean
≤ 10°, ...). Patients differ: a frozen shoulder may be prescribed 110°, and a
person who always leans 4° is not making an error. Here a short supervised
calibration sets the reference instead: the therapist watches the patient do
a few correct repetitions (or enters the target ROM), and later repetitions
are judged by how far they fall from that reference.

``relative_features`` turns a repetition's features into differences from the
reference, so the usual ``Rules`` / ``evaluate`` / ``tune_rules`` machinery
applies unchanged; only the meaning of the thresholds changes:

  target_peak          peak − reference peak must be ≥ this (degrees, e.g. −15)
  max_trunk_lean       trunk lean − reference lean (degrees)
  max_elevation        shoulder rise − reference rise (fraction of trunk length)
  min_elbow            elbow − reference elbow (degrees, e.g. −20)
  min_duration         duration / reference duration (ratio, e.g. 0.5)
  max_plane_deviation  plane − reference plane (degrees; off by default)

``personal_rules`` gives starting tolerances; like the proposal's thresholds
they are a choice to check on pilot data. Nothing here changes the default
(Table 3) rules.
"""
from dataclasses import replace
import math

import numpy as np

from scoring import OFF, SEARCH_SPACE, Rules

REFERENCE_KEYS = ('peak_angle', 'trunk_lean_change', 'shoulder_elevation', 'elbow_min',
                  'duration_s', 'plane_angle')


def reference_from(repetitions):
  """Median of each feature over the reference repetitions (list of feature dicts)."""
  if not repetitions:
    raise ValueError('at least one reference repetition is needed')
  reference = {}
  for key in REFERENCE_KEYS:
    values = [r.get(key, float('nan')) for r in repetitions]
    values = [v for v in values if v is not None and math.isfinite(v)]
    reference[key] = float(np.median(values)) if values else float('nan')
  return reference


def reference_from_target(target_peak, **typical):
  """Reference when the therapist only enters the target angle (degrees).

  The other features fall back to what a careful repetition looks like
  (no lean, no shrug, straight elbow); pass any of them to override.
  """
  reference = {'peak_angle': float(target_peak), 'trunk_lean_change': 0.0,
               'shoulder_elevation': 0.0, 'elbow_min': 180.0, 'duration_s': float('nan'),
               'plane_angle': float('nan')}
  reference.update(typical)
  return reference


def relative_features(features, reference):
  """Feature dict expressed as differences from ``reference`` (see module doc)."""
  relative = dict(features)
  relative['peak_angle'] = features['peak_angle'] - reference['peak_angle']
  relative['trunk_lean_change'] = features['trunk_lean_change'] - reference['trunk_lean_change']
  relative['shoulder_elevation'] = (features['shoulder_elevation']
                                    - reference['shoulder_elevation'])
  relative['elbow_min'] = features['elbow_min'] - reference['elbow_min']
  duration = reference.get('duration_s', float('nan'))
  # Without a reference duration the ratio is 1 (the rule cannot fire).
  relative['duration_s'] = (features['duration_s'] / duration
                            if math.isfinite(duration) and duration > 0 else 1.0)
  plane = reference.get('plane_angle', float('nan'))
  value = features.get('plane_angle', float('nan'))
  relative['plane_angle'] = value - plane if math.isfinite(plane) else float('nan')
  return relative


def personal_rules(**changes):
  """Starting tolerances for relative features (see module doc for units)."""
  rules = Rules(target_peak=-15.0, max_trunk_lean=8.0, max_elevation=0.05, min_elbow=-20.0,
                min_duration=0.5, target_plane=0.0, max_plane_deviation=OFF)
  return replace(rules, **changes)


PERSONAL_SEARCH_SPACE = {
    'target_peak': [-OFF] + list(np.arange(-60.0, 10.1, 2.5)),
    'max_trunk_lean': list(np.arange(1.0, 30.1, 1.0)) + [OFF],
    'max_elevation': list(np.arange(0.0, 0.30, 0.01)) + [OFF],
    'min_elbow': [-OFF] + list(np.arange(-60.0, 0.1, 2.5)),
    'min_duration': [-OFF] + list(np.arange(0.3, 1.31, 0.05)),
}
PERSONAL_PLANE_SEARCH_SPACE = {**PERSONAL_SEARCH_SPACE,
                               'max_plane_deviation': list(np.arange(5.0, 60.1, 2.5)) + [OFF]}
assert set(PERSONAL_SEARCH_SPACE) == set(SEARCH_SPACE)


def evaluate_personal(features, reference, rules=None):
  """(correct, error types, score 0–100) of one repetition against the person's reference.

  Like ``scoring.evaluate``, but the range part of the score is measured
  against the person's own target (reference peak + tolerance), because the
  relative thresholds cannot be divided by.
  """
  from scoring import evaluate
  rules = rules or personal_rules()
  correct, errors, _ = evaluate(relative_features(features, reference), rules)
  target = reference['peak_angle'] + rules.target_peak
  if math.isfinite(target) and target > 0 and math.isfinite(features['peak_angle']):
    range_part = min(1.0, features['peak_angle'] / target)
  else:
    range_part = 1.0
  compensation = sum(1 for error in errors if error != 'incomplete_range')
  return correct, errors, round(max(0.0, 100.0 * range_part - 20.0 * compensation), 1)
