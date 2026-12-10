import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from exercise_session import ExerciseSession, draw_feedback, save_results
from test_features_scoring import abduction

FPS = 30


def frames(*repetitions, rest_seconds=1.0):
  """Image-like points (pixels, y down) for a set of abduction repetitions."""
  rest = abduction(0, seconds=rest_seconds)
  parts = [rest.points]
  for kwargs in repetitions:
    parts += [abduction(**kwargs).points, rest.points]
  return np.concatenate(parts) * 400 + np.array([640, 360, 0])


def run(session, points):
  results, warnings = [], []
  for frame in points:
    feedback = session.update(frame, np.ones(33))
    warnings.append(feedback.warnings)
    if feedback.finished is not None:
      results.append(feedback.finished)
  final = session.finish()
  return results + ([final] if final else []), warnings


class ExerciseSessionTests(unittest.TestCase):
  def test_counts_and_judges_with_table_3_rules(self):
    points = frames({'peaks': 160}, {'peaks': 100}, {'peaks': 160, 'lean': 25})
    session = ExerciseSession('abduction', 'right', FPS)
    results, warnings = run(session, points)
    self.assertEqual([r.number for r in results], [1, 2, 3])
    self.assertTrue(results[0].correct)
    self.assertEqual(results[1].errors, ['incomplete_range'])
    self.assertIn('trunk_lean', results[2].errors)
    self.assertIn('Gövdeni eğme, dik dur', results[2].messages)
    # The lean is reported while the arm is still moving.
    self.assertTrue(any('Gövdeni eğme, dik dur' in w for w in warnings))
    self.assertEqual(session.summary()['correct'], 1)

  def test_calibration_sets_a_personal_reference(self):
    # A patient whose good repetitions only reach 110°: Table 3 would reject all.
    good = {'peaks': 110}
    points = frames(good, good, good, good, {'peaks': 70})
    session = ExerciseSession('abduction', 'right', FPS, calibration_reps=3)
    results, _ = run(session, points)
    self.assertEqual([r.correct for r in results], [None, None, None, True, False])
    self.assertEqual(results[0].messages, ['Kalibrasyon 1/3'])
    self.assertEqual(results[4].errors, ['incomplete_range'])
    self.assertAlmostEqual(session.target, session.reference['peak_angle'] - 15)
    summary = session.summary()
    self.assertEqual((summary['calibration'], summary['judged'], summary['correct']), (3, 2, 1))

  def test_missing_pose_and_hidden_joints(self):
    session = ExerciseSession('abduction', 'left', FPS, language='en')
    feedback = session.update(None)
    self.assertFalse(feedback.visible)
    self.assertEqual(feedback.warnings, ['Arm and trunk not visible, step into view'])
    self.assertTrue(math.isnan(feedback.angle))
    with self.assertRaises(ValueError):
      ExerciseSession('abduction', 'both', FPS)

  def test_drawing_and_saving(self):
    points = frames({'peaks': 160})
    session = ExerciseSession('abduction', 'right', FPS)
    results, _ = run(session, points)
    feedback = session.update(points[0], np.ones(33))
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    drawn = draw_feedback(image, feedback, session, results[-1])
    self.assertEqual(drawn.shape, image.shape)
    self.assertGreater(int(drawn.sum()), 0)
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'set_repetitions.csv'
      save_results(session, path)
      lines = path.read_text(encoding='utf-8').splitlines()
    self.assertEqual(len(lines), 2)
    self.assertTrue(lines[0].startswith('number,start_frame'))


if __name__ == '__main__':
  unittest.main()
