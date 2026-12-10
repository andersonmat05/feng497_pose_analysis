import math
import tempfile
import unittest
from pathlib import Path

from app import build_layout, history_rows, prescription_label, run_set, summary_text
from database import Database, progress_chart
from exercise_session import RepetitionResult


def result(number, correct, score=100.0, errors=(), peak=120.0):
  return RepetitionResult(number, 0, 10, correct, list(errors), score,
                          {'peak_angle': peak, 'rom': peak - 20, 'duration_s': 4.0,
                           'trunk_lean_change': 2.0, 'shoulder_elevation': 0.02,
                           'elbow_min': 170.0}, [])


class FakeSession:
  def __init__(self, results, reference=None):
    self.results = results
    self.reference = reference

  def summary(self):
    judged = [r for r in self.results if r.correct is not None]
    return {'repetitions': len(self.results), 'calibration': len(self.results) - len(judged),
            'judged': len(judged), 'correct': sum(r.correct for r in judged),
            'mean_score': sum(r.score for r in judged) / len(judged), 'errors': {}}


class DatabaseTests(unittest.TestCase):
  def setUp(self):
    self.folder = tempfile.TemporaryDirectory()
    self.db = Database(Path(self.folder.name) / 'test.db')

  def tearDown(self):
    self.db.close()
    self.folder.cleanup()

  def test_prescriptions_sessions_and_history(self):
    self.db.add_patient('H-001')
    self.db.add_patient('H-001')                      # adding twice is harmless
    self.assertEqual(self.db.patients(), ['H-001'])
    with self.assertRaises(ValueError):
      self.db.add_patient('  ')
    first = self.db.prescribe('H-001', 'abduction', 'right', target_angle=120, sets=2)
    second = self.db.prescribe('H-001', 'abduction', 'right')          # replaces the first
    self.assertEqual([p['id'] for p in self.db.prescriptions('H-001')], [second])
    self.assertEqual(len(self.db.prescriptions('H-001', active_only=False)), 2)
    self.db.save_session(first, [result(1, True, peak=110), result(2, False, 60,
                                                                   ['incomplete_range'], 80)])
    self.db.save_session(second, [result(1, None, math.nan), result(2, True, peak=130)], 2)
    history = self.db.history('H-001')
    self.assertEqual([h['repetitions'] for h in history], [2, 2])
    self.assertEqual(history[0]['correct_rate'], 0.5)
    self.assertEqual(history[0]['errors'], {'incomplete_range': 1})
    self.assertEqual(history[1]['calibration'], 1)
    self.assertEqual(history[1]['correct_rate'], 1.0)
    self.assertEqual(len(self.db.history('H-001', 'flexion')), 0)
    rows = history_rows(history)
    self.assertEqual(rows[0][5], '%50')
    self.assertIn('eksik açı 1', rows[0][8])
    with self.assertRaises(Exception):
      self.db.prescribe('H-001', 'rotation', 'right')

  def test_reference_is_stored_and_used_for_later_sets(self):
    self.db.add_patient('H-002')
    pid = self.db.prescribe('H-002', 'flexion', 'left', repetitions=5, calibration_reps=3)
    calls = []

    def runner(model, source, **kwargs):
      calls.append(kwargs)
      if 'reference' in kwargs:
        return FakeSession([result(1, True)])
      return FakeSession([result(1, None, math.nan), result(2, True)],
                         reference={'peak_angle': 140.0, 'duration_s': math.nan})

    prescription = self.db.prescription(pid)
    self.assertIn('kalibrasyon', prescription_label(prescription))
    summary = run_set(self.db, prescription, 'model', '0', 1, runner=runner)
    self.assertEqual(calls[0], {'exercise': 'flexion', 'arm': 'left', 'max_repetitions': 5,
                                'calibration_reps': 3})
    self.assertIn('1 kalibrasyon tekrarı', summary_text(summary))
    prescription = self.db.prescription(pid)
    self.assertEqual(prescription['reference']['peak_angle'], 140.0)
    self.assertTrue(math.isnan(prescription['reference']['duration_s']))
    # A stored reference works with the personal rules (NaN, not None).
    from personal import relative_features
    stored = dict(prescription['reference'], trunk_lean_change=1.0, shoulder_elevation=0.0,
                  elbow_min=170.0, plane_angle=float('nan'))
    self.assertEqual(relative_features(result(1, True).features, stored)['duration_s'], 1.0)
    self.assertIn('referans kayıtlı', prescription_label(prescription))
    run_set(self.db, prescription, 'model', '0', 2, runner=runner)
    self.assertIn('reference', calls[1])
    self.db.clear_reference(pid)
    self.assertIsNone(self.db.prescription(pid)['reference'])
    self.assertIsNone(run_set(self.db, self.db.prescription(pid), 'm', '0',
                              runner=lambda *a, **k: None))
    self.assertEqual(summary_text(None), 'Tekrar bulunamadı.')

  def test_target_angle_prescription_and_chart(self):
    self.db.add_patient('H-003')
    pid = self.db.prescribe('H-003', 'abduction', 'right', target_angle=110)
    seen = {}

    def runner(model, source, **kwargs):
      seen.update(kwargs)
      return FakeSession([result(1, True, peak=112)])

    run_set(self.db, self.db.prescription(pid), 'model', 'video.mp4', runner=runner)
    self.assertEqual(seen['target'], 110)
    self.assertIsNone(self.db.prescription(pid)['reference'])        # nothing to calibrate
    path = Path(self.folder.name) / 'chart.png'
    progress_chart(self.db.history('H-003'), path, 'H-003', 110)
    self.assertGreater(path.stat().st_size, 1000)


class LayoutTests(unittest.TestCase):
  def test_layout_builds_without_a_window(self):
    import PySimpleGUI as sg
    layout = build_layout(sg)
    self.assertEqual(len(layout), 2)


if __name__ == '__main__':
  unittest.main()
