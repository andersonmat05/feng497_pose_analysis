import math
import unittest

import numpy as np

from datasets.common import INDEX, Skeleton, empty_frames
from features import frame_features, repetition_features, symmetry_index
from scoring import OFF, Rules, evaluate, leave_one_subject_out, metrics, tune_rules


def abduction(peaks, fps=30, seconds=4.0, lean=0.0, shrug=0.0, elbow_bend=0.0):
  """Synthetic right-arm abduction in MediaPipe world axes (y down), facing the camera.

  The arm rises from the side to ``peaks`` degrees and back, following a sine.
  ``lean`` tilts the trunk sideways (degrees at the peak), ``shrug`` raises the
  right shoulder (metres at the peak), ``elbow_bend`` flexes the elbow (degrees).
  """
  frames = int(seconds * fps)
  points, visibility = empty_frames(frames)
  for f in range(frames):
    phase = math.sin(math.pi * f / (frames - 1))
    tilt = math.radians(lean * phase)
    up = np.array([math.sin(tilt), -math.cos(tilt), 0.0])        # leaning towards +x
    across = np.array([math.cos(tilt), math.sin(tilt), 0.0])     # right → left shoulder
    hip_mid = np.zeros(3)
    shoulder_mid = hip_mid + 0.5 * up
    left_shoulder = shoulder_mid + 0.18 * across
    right_shoulder = shoulder_mid - 0.18 * across + shrug * phase * up
    angle = math.radians(peaks * phase)
    arm = -math.cos(angle) * up - math.sin(angle) * across       # right arm moves to -x
    elbow = right_shoulder + 0.28 * arm
    bend = math.radians(elbow_bend * phase)
    forearm = math.cos(bend) * arm + math.sin(bend) * np.array([0.0, 0.0, -1.0])
    coords = {
        'left_hip': hip_mid + 0.1 * across, 'right_hip': hip_mid - 0.1 * across,
        'left_shoulder': left_shoulder, 'right_shoulder': right_shoulder,
        'left_elbow': left_shoulder + 0.28 * -up, 'left_wrist': left_shoulder + 0.53 * -up,
        'right_elbow': elbow, 'right_wrist': elbow + 0.25 * forearm}
    for name, value in coords.items():
      points[f, INDEX[name]] = value
      visibility[f, INDEX[name]] = 1
  return Skeleton(points, visibility, fps)


class FrameFeatureTests(unittest.TestCase):
  def test_theta_follows_the_arm_and_elbow_is_straight(self):
    per_frame = frame_features(abduction(160), 'right')
    theta = per_frame['theta']
    self.assertLess(theta[0], 12)                 # hip is slightly inside the shoulder
    self.assertAlmostEqual(theta.max(), 160 + (theta[0]), delta=2)
    np.testing.assert_allclose(per_frame['elbow'], 180, atol=1e-6)
    np.testing.assert_allclose(per_frame['trunk_incl'], 0, atol=1e-6)

  def test_symmetry_index(self):
    self.assertAlmostEqual(symmetry_index(100, 100), 0)
    self.assertAlmostEqual(symmetry_index(90, 110), 20)


class RepetitionTests(unittest.TestCase):
  def test_correct_repetition_passes_proposal_rules(self):
    feats = repetition_features(abduction(150), 'right', 'abduction', smoothing=1)
    self.assertGreater(feats['peak_angle'], 150)
    self.assertAlmostEqual(feats['rom'], 150, delta=6)  # neutral = mean of first 3 frames
    self.assertGreater(feats['duration_s'], 2.0)
    correct, errors, score = evaluate(feats, Rules.for_exercise('abduction'))
    self.assertTrue(correct, errors)
    self.assertEqual(score, 100.0)

  def test_each_error_type_is_detected(self):
    cases = {
        'incomplete_range': abduction(80),
        'trunk_lean': abduction(150, lean=20),
        'shoulder_elevation': abduction(150, shrug=0.08),
        'elbow_flexion': abduction(150, elbow_bend=60),
        'excessive_speed': abduction(150, seconds=1.0),
    }
    rules = Rules.for_exercise('abduction')
    for expected, skeleton in cases.items():
      feats = repetition_features(skeleton, 'right', 'abduction', smoothing=1)
      correct, errors, score = evaluate(feats, rules)
      self.assertFalse(correct, expected)
      self.assertIn(expected, errors, (expected, errors))
      self.assertLess(score, 100)


class ScoringTests(unittest.TestCase):
  def test_metrics_treat_incorrect_as_positive(self):
    m = metrics([True, True, False, False], [True, False, False, True])
    self.assertEqual((m['tp'], m['fn'], m['fp'], m['tn']), (1, 1, 1, 1))
    self.assertAlmostEqual(m['accuracy'], 0.5)
    self.assertAlmostEqual(m['kappa'], 0.0)

  def rows(self):
    rows, labels, subjects = [], [], []
    for subject in range(4):
      for correct, peak in ((True, 160), (True, 155), (False, 110), (False, 120)):
        rows.append({'peak_angle': peak + subject, 'trunk_lean_change': 1.0,
                     'shoulder_elevation': 0.02, 'elbow_min': 170.0, 'duration_s': 3.0})
        labels.append(correct)
        subjects.append(subject)
    return rows, labels, subjects

  def test_tuning_finds_a_separating_threshold(self):
    rows, labels, _ = self.rows()
    rules, best = tune_rules(rows, labels, Rules(target_peak=170))
    self.assertEqual(best, 1.0)
    self.assertTrue(123 < rules.target_peak <= 155)

  def test_off_value_disables_a_rule(self):
    row = {'peak_angle': 160, 'trunk_lean_change': 50, 'shoulder_elevation': 0,
           'elbow_min': 170, 'duration_s': 3}
    self.assertFalse(evaluate(row, Rules())[0])
    self.assertTrue(evaluate(row, Rules(max_trunk_lean=OFF))[0])

  def test_leave_one_subject_out_predicts_every_row(self):
    rows, labels, subjects = self.rows()
    predictions, fold_rules = leave_one_subject_out(rows, labels, subjects, Rules())
    self.assertEqual(sorted(fold_rules), [0, 1, 2, 3])
    self.assertEqual(predictions, labels)


if __name__ == '__main__':
  unittest.main()
