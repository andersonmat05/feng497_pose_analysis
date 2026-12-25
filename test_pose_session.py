import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pose_analysis
from pose_session import MovementTiming, PoseSession, show_session_summary


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.session = PoseSession([
            {'pose_id': 'rest', 'name': ''},
            {'pose_id': 'rest2', 'name': '  '},
            {'pose_id': 'arm', 'name': 'Arm'},
            {'pose_id': 'leg', 'name': 'Leg'},
        ])

    def observe(self, pose_id, score=100, timestamp_ms=None):
        self.session.observe(SimpleNamespace(pose_id=pose_id, score=score)
                             if pose_id is not None else None, timestamp_ms)

    def test_movement_times_exclude_holds_and_include_unrecognized_frames(self):
        self.observe('rest', timestamp_ms=0)
        self.observe('rest2', timestamp_ms=1000)
        self.observe(None, timestamp_ms=1200)
        self.observe('arm', 80, 1500)
        self.observe('arm', 100, 3500)
        self.observe(None, timestamp_ms=3700)
        self.observe('rest', timestamp_ms=4300)
        self.observe('rest', timestamp_ms=5000)
        self.observe('leg', 60, 5200)
        self.observe('arm', 10, 5400)
        self.observe('rest2', timestamp_ms=5800)
        self.observe('arm', 70, 7000)
        self.assertEqual(self.session.results(), (
            [('Arm', 'arm', 2, 80), ('Leg', 'leg', 1, 60)], 220 / 3))
        self.assertEqual(self.session.timings['arm'],
                         [MovementTiming(500, 800), MovementTiming(1200, None)])
        self.assertEqual(self.session.timings['leg'], [MovementTiming(200, 600)])

    def test_counts_only_after_rest_and_averages_each_repetition(self):
        self.observe('arm', 50)  # No rest has been seen yet.
        self.observe('rest')
        self.observe('arm', 80)
        self.observe(None)
        self.observe('arm', 100)
        self.observe('leg', 20)  # Changing exercises does not establish rest.
        self.observe('rest2')
        self.observe('arm', 60)
        self.observe('rest')
        self.observe('leg', 90)
        rows, general = self.session.results()
        self.assertEqual(rows, [('Arm', 'arm', 2, 75), ('Leg', 'leg', 1, 90)])
        self.assertEqual(general, 80)
        self.assertEqual(self.session.results(), (rows, general))

    def test_empty_session_and_unknown_frames(self):
        self.observe(None)
        self.observe('unknown')
        rows, general = self.session.results()
        self.assertEqual(rows, [('Arm', 'arm', 0, None), ('Leg', 'leg', 0, None)])
        self.assertIsNone(general)

    def test_headless_error_never_loads_ui(self):
        with patch.object(pose_analysis, '_load_ui') as ui, \
                patch('sys.stderr', new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit) as exit_error:
                pose_analysis.main(['--headless'])
            self.assertEqual(exit_error.exception.code, 2)
            with self.assertRaises(SystemExit) as exit_error:
                pose_analysis.main(['--model', 'model', '--headless', '--video', ''])
            self.assertEqual(exit_error.exception.code, 1)
            self.assertIn('No video source', stderr.getvalue())
            ui.assert_not_called()


if __name__ == '__main__':
    unittest.main()
