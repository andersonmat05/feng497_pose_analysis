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

    def test_summary_window_includes_zero_counts_and_general_score(self):
        self.observe('rest', timestamp_ms=0)
        self.observe('arm', 80, 500)
        self.observe('rest', timestamp_ms=1250)
        self.observe('arm', 80, 2250)
        sg = Mock()
        show_session_summary(self.session, sg)
        self.assertEqual(sg.Table.call_args.kwargs['values'],
                         [['Arm', 2, '80.0', '0.750', '0.750'], ['Leg', 0, '-', '-', '-']])
        self.assertEqual(sg.Table.call_args.kwargs['headings'],
                         ['Exercise', 'Repetitions', 'Score', 'Avg. reach (s)', 'Avg. return (s)'])
        self.assertTrue(any('80.0/100' in str(call.args) for call in sg.Text.call_args_list))
        sg.Window.return_value.read.assert_called_once()
        sg.Window.return_value.close.assert_called_once()

    def test_video_end_and_preview_close_show_results(self):
        templates = [{'pose_id': 'rest', 'name': ''}, {'pose_id': 'arm', 'name': 'Arm'}]
        world = [SimpleNamespace(x=0.1, y=0.1, z=0.1, visibility=1.0) for _ in range(33)]
        detection = SimpleNamespace(pose_world_landmarks=[world])
        for close_preview, headless in ((False, False), (True, False), (False, True)):
            with self.subTest(close_preview=close_preview, headless=headless):
                capture = Mock()
                capture.isOpened.return_value = True
                frame = np.zeros((10, 10, 3), dtype=np.uint8)
                capture.read.side_effect = [(True, frame)] * 3 + [(False, None)]
                capture.get.side_effect = [10, 260, 700]
                detector = Mock()
                detector.detect_for_video.return_value = detection
                vision = SimpleNamespace(PoseLandmarkerOptions=Mock(),
                    RunningMode=SimpleNamespace(VIDEO=1),
                    PoseLandmarker=SimpleNamespace(create_from_options=Mock(return_value=detector)))
                python = SimpleNamespace(BaseOptions=Mock(Delegate=SimpleNamespace(CPU=1, GPU=2)))
                preview = Mock()
                preview.show.side_effect = [True, True, not close_preview]
                assessments = [SimpleNamespace(pose_id='rest', score=100, cue='Rest'),
                               SimpleNamespace(pose_id='arm', score=80, cue='Adjust'),
                               SimpleNamespace(pose_id='arm', score=100, cue='Good')]
                summary = Mock()
                draw = Mock(return_value=frame)
                recorder = Mock()
                ui = Mock(return_value=(Mock(), Mock(return_value=preview)))
                with patch.multiple(pose_analysis, vision=vision, python=python,
                        get_csv_path=Mock(return_value='unused.csv'), PoseCsvRecorder=recorder,
                        get_pose_template_csv_path=Mock(return_value='unused.csv'),
                        create_pose_template_csv=Mock(), load_pose_templates=Mock(return_value=templates),
                        get_pose_rotations=Mock(return_value={}),
                        calculate_spine_rotations=Mock(return_value=(0, 0, 0, None)),
                        match_pose_template=Mock(side_effect=assessments),
                        draw_landmarks_on_image=draw,
                        _load_ui=ui, show_session_summary=summary):
                    with patch.object(pose_analysis.cv2, 'VideoCapture', return_value=capture):
                        with patch('sys.stdout', new_callable=io.StringIO) as output:
                            args = ['--model', 'model', '--video', 'video']
                            pose_analysis.main(args if headless else args + ['--preview'])
                capture.release.assert_called_once()
                detector.close.assert_called_once()
                recorder.return_value.close.assert_called_once()
                self.assertEqual(recorder.return_value.write.call_count, 3)
                if headless:
                    ui.assert_not_called()
                    draw.assert_not_called()
                    summary.assert_not_called()
                    result = json.loads(output.getvalue())
                    self.assertEqual(result['general_score'], 90)
                    self.assertEqual(result['exercises'][0]['repetitions'],
                                     [{'score': 90, 'reach_ms': 250, 'return_ms': None}])
                    continue
                session = summary.call_args.args[0]
                self.assertEqual(session.results(), ([('Arm', 'arm', 1, 90)], 90))
                self.assertEqual(session.timings['arm'], [MovementTiming(250, None)])
                self.assertEqual(draw.call_args_list[0].args[5:7], ([''], ['']))
                self.assertEqual(draw.call_args_list[1].args[5:7], (['Arm'], ['Adjust']))
                self.assertEqual(preview.close.call_count, 1)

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
