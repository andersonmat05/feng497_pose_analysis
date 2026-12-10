import math
import unittest

import numpy as np

from datasets.common import INDEX, Skeleton, drop_depth, empty_frames, slice_frames
from features import arm_elevation, frame_features, repetition_features, symmetry_index
from dataclasses import replace

from scoring import (OFF, PLANE_SEARCH_SPACE, Rules, evaluate, leave_one_subject_out, metrics,
                     plane_deviation, tune_rules)
from validation import agreement, best_lag


def abduction(peaks, fps=30, seconds=4.0, lean=0.0, shrug=0.0, elbow_bend=0.0, plane=0.0):
  """Synthetic right-arm abduction in MediaPipe world axes (y down), facing the camera.

  The arm rises from the side to ``peaks`` degrees and back, following a sine.
  ``lean`` tilts the trunk sideways (degrees at the peak), ``shrug`` raises the
  right shoulder (metres at the peak), ``elbow_bend`` flexes the elbow (degrees),
  ``plane`` turns the arm's path forward from the side by that many degrees.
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
    forward = np.cross(across, up)                               # towards the camera
    turn = math.radians(plane)
    sideways = math.cos(turn) * -across + math.sin(turn) * forward
    arm = -math.cos(angle) * up + math.sin(angle) * sideways     # right arm moves to -x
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


class ValidationTests(unittest.TestCase):
  def test_agreement_reports_bias_and_limits(self):
    reference = np.array([10.0, 20.0, 30.0, 40.0, np.nan])
    estimate = np.array([12.0, 21.0, 33.0, 42.0, 50.0])
    stats = agreement(reference, estimate)
    self.assertEqual(stats['n'], 4)
    self.assertAlmostEqual(stats['bias'], 2.0)
    self.assertAlmostEqual(stats['mae'], 2.0)
    sd = np.std([2.0, 1.0, 3.0, 2.0], ddof=1)
    self.assertAlmostEqual(stats['loa_low'], 2.0 - 1.96 * sd)
    self.assertAlmostEqual(stats['loa_high'], 2.0 + 1.96 * sd)
    self.assertIsNone(agreement([1.0, np.nan], [1.0, 2.0]))

  def test_best_lag_finds_a_delayed_copy(self):
    t = np.arange(300)
    reference = 90 + 60 * np.sin(t / 15.0)
    delayed = np.concatenate([np.full(4, np.nan), reference[:-4]])
    lag, r = best_lag(reference, delayed)
    self.assertEqual(lag, 4)
    self.assertGreater(r, 0.999)


class PlaneOfElevationTests(unittest.TestCase):
  def test_side_and_forward_paths(self):
    side = repetition_features(abduction(150), 'right', 'abduction', smoothing=1)
    forward = repetition_features(abduction(150, plane=40), 'right', 'abduction', smoothing=1)
    self.assertAlmostEqual(side['plane_angle'], 0.0, delta=1.0)
    self.assertAlmostEqual(forward['plane_angle'], 40.0, delta=1.0)
    # θ is measured to the shoulder→hip line, which leans inwards, so the path changes it a little.
    self.assertAlmostEqual(forward['peak_angle'], side['peak_angle'], delta=4.0)

  def test_plane_rule_is_off_by_default_and_catches_forward_drift(self):
    feats = repetition_features(abduction(155, plane=40), 'right', 'abduction', smoothing=1)
    rules = Rules.for_exercise('abduction')
    self.assertTrue(evaluate(feats, rules)[0])
    correct, errors, _ = evaluate(feats, replace(rules, max_plane_deviation=20.0))
    self.assertFalse(correct)
    self.assertEqual(errors, ['wrong_plane'])

  def test_target_plane_per_exercise_and_wrap_around(self):
    flexion = Rules.for_exercise('flexion')
    self.assertEqual(flexion.target_plane, 90.0)
    self.assertAlmostEqual(plane_deviation({'plane_angle': 80.0}, flexion), 10.0)
    self.assertAlmostEqual(plane_deviation({'plane_angle': -170.0}, Rules(target_plane=170.0)), 20.0)
    self.assertTrue(math.isnan(plane_deviation({}, flexion)))

  def test_plane_threshold_is_tuned_only_when_asked(self):
    # Peaks interleave between the classes, so only the plane separates them.
    cases = ((150, 0, True), (156, 35, False), (162, 5, True), (168, 40, False),
             (174, 10, True), (180, 45, False))
    rows = [repetition_features(abduction(peak, plane=plane), 'right', 'abduction', smoothing=1)
            for peak, plane, _ in cases]
    labels = [label for _, _, label in cases]
    start = Rules.for_exercise('abduction')
    _, default_score = tune_rules(rows, labels, start)
    rules, plane_score = tune_rules(rows, labels, start, search_space=PLANE_SEARCH_SPACE)
    self.assertLess(default_score, 1.0)
    self.assertEqual(plane_score, 1.0)
    self.assertTrue(10.0 <= rules.max_plane_deviation < 35.0)


class ArmElevationTests(unittest.TestCase):
  def test_elevation_follows_wrist_height_in_any_plane(self):
    for plane in (0.0, 60.0):
      skeleton = abduction(150, plane=plane)
      elevation = arm_elevation(skeleton, 'right')
      self.assertAlmostEqual(float(elevation[0]), 0, delta=1)
      self.assertAlmostEqual(float(np.nanmax(elevation)), 150, delta=1)

  def test_elevation_in_2d_does_not_jump_when_the_arm_comes_forward(self):
    flat = drop_depth(abduction(150, plane=80.0))
    self.assertTrue(np.all(flat.points[:, :, 2] == 0))
    elevation = arm_elevation(flat, 'right')
    self.assertAlmostEqual(float(np.nanmax(elevation)), 150, delta=3)
    self.assertLess(float(np.nanmax(np.abs(np.diff(elevation)))), 10)

  def test_slice_frames_keeps_rate_and_selects_frames(self):
    skeleton = abduction(90)
    part = slice_frames(skeleton, slice(10, 20))
    self.assertEqual(part.points.shape[0], 10)
    self.assertEqual(part.fps, skeleton.fps)


class PerErrorMetricsTests(unittest.TestCase):
  def test_each_error_type_is_scored_on_its_own(self):
    from scoring import per_error_metrics
    true_errors = [[], ['trunk_lean'], ['trunk_lean'], ['incomplete_range'], []]
    found = [[], ['trunk_lean'], [], ['incomplete_range', 'trunk_lean'], []]
    result = per_error_metrics(true_errors, found, ['trunk_lean', 'incomplete_range'])
    lean = result['trunk_lean']
    self.assertEqual((lean['tp'], lean['fn'], lean['fp'], lean['tn']), (1, 1, 1, 2))
    self.assertEqual(result['incomplete_range']['recall'], 1.0)
    self.assertEqual(result['incomplete_range']['precision'], 1.0)
    with self.assertRaises(ValueError):
      per_error_metrics([[]], [])
