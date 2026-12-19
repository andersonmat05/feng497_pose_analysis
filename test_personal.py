import math
import unittest

from personal import (PERSONAL_SEARCH_SPACE, evaluate_personal, personal_rules, reference_from,
                      reference_from_target, relative_features)
from scoring import evaluate, leave_one_subject_out


def rep(peak, lean=1.0, elevation=0.02, elbow=170.0, duration=4.0, plane=0.0):
  return {'peak_angle': peak, 'trunk_lean_change': lean, 'shoulder_elevation': elevation,
          'elbow_min': elbow, 'duration_s': duration, 'plane_angle': plane}


class PersonalReferenceTests(unittest.TestCase):
  def test_reference_is_the_median_and_skips_missing_values(self):
    reference = reference_from([rep(100), rep(110, plane=float('nan')), rep(120)])
    self.assertEqual(reference['peak_angle'], 110)
    self.assertEqual(reference['plane_angle'], 0.0)
    with self.assertRaises(ValueError):
      reference_from([])

  def test_low_reaching_patient_is_judged_against_their_own_range(self):
    reference = reference_from([rep(110), rep(112), rep(108)])
    rules = personal_rules()
    good = relative_features(rep(105), reference)
    short = relative_features(rep(80), reference)
    leaning = relative_features(rep(110, lean=15.0), reference)
    rushed = relative_features(rep(110, duration=1.5), reference)
    self.assertTrue(evaluate(good, rules)[0])          # Table 3 would say "incomplete"
    self.assertEqual(evaluate(short, rules)[1], ['incomplete_range'])
    self.assertEqual(evaluate(leaning, rules)[1], ['trunk_lean'])
    self.assertEqual(evaluate(rushed, rules)[1], ['excessive_speed'])

  def test_score_counts_the_range_against_the_personal_target(self):
    reference = reference_from([rep(110)])
    self.assertEqual(evaluate_personal(rep(105), reference), (True, [], 100.0))
    correct, errors, score = evaluate_personal(rep(57.5, lean=15.0), reference)
    self.assertFalse(correct)
    self.assertEqual(errors, ['incomplete_range', 'trunk_lean'])
    self.assertEqual(score, 40.5)                 # 100 × 57.5/95 − 20 for the lean

  def test_target_entered_by_the_therapist(self):
    reference = reference_from_target(120)
    rules = personal_rules()
    self.assertTrue(evaluate(relative_features(rep(118), reference), rules)[0])
    self.assertFalse(evaluate(relative_features(rep(95), reference), rules)[0])
    # No reference duration: the speed rule cannot fire.
    self.assertEqual(relative_features(rep(118, duration=0.4), reference)['duration_s'], 1.0)
    self.assertTrue(math.isnan(relative_features(rep(118), reference)['plane_angle']))

  def test_tolerances_can_be_tuned_per_person_held_out(self):
    rows, labels, subjects = [], [], []
    for person, own_peak in enumerate((100, 130, 160)):
      reference = reference_from([rep(own_peak)])
      for k in range(6):
        rows.append(relative_features(rep(own_peak - 2 * k), reference))
        labels.append(True)
        rows.append(relative_features(rep(own_peak - 40 - 2 * k), reference))
        labels.append(False)
        subjects += [person, person]
    predictions, _ = leave_one_subject_out(rows, labels, subjects, personal_rules(),
                                           search_space=PERSONAL_SEARCH_SPACE)
    self.assertEqual(predictions, labels)


if __name__ == '__main__':
  unittest.main()
