import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pose_analysis
from pose_session import PoseSession, show_session_summary


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.session = PoseSession([
            {'pose_id': 'rest', 'name': ''},
            {'pose_id': 'rest2', 'name': '  '},
            {'pose_id': 'arm', 'name': 'Arm'},
            {'pose_id': 'leg', 'name': 'Leg'},
        ])

    def observe(self, pose_id, score=100):
        self.session.observe(SimpleNamespace(pose_id=pose_id, score=score)
                             if pose_id is not None else None)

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
        self.observe('rest')
        self.observe('arm', 80)
        sg = Mock()
        show_session_summary(self.session, sg)
        self.assertEqual(sg.Table.call_args.kwargs['values'],
                         [['Arm', 1, '80.0'], ['Leg', 0, '--']])
        self.assertEqual(sg.Table.call_args.kwargs['headings'],
                         ['Pose', 'Repetitions', 'Average score'])
        self.assertTrue(any('80.0/100' in str(call.args) for call in sg.Text.call_args_list))
        sg.Window.return_value.read.assert_called_once()
        sg.Window.return_value.close.assert_called_once()

    def test_video_end_and_preview_close_show_results(self):
        templates = [{'pose_id': 'rest', 'name': ''}, {'pose_id': 'arm', 'name': 'Arm'}]
        world = [SimpleNamespace(x=0.1, y=0.1, z=0.1, visibility=1.0) for _ in range(33)]
        detection = SimpleNamespace(pose_world_landmarks=[world])
        for close_preview in (False, True):
            with self.subTest(close_preview=close_preview):
                capture = Mock()
                capture.isOpened.return_value = True
                frame = np.zeros((10, 10, 3), dtype=np.uint8)
                capture.read.side_effect = [(True, frame)] * 3 + [(False, None)]
                capture.get.return_value = 10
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
                with patch.multiple(pose_analysis, vision=vision, python=python,
                        get_csv_path=Mock(return_value='unused.csv'), PoseCsvRecorder=Mock(),
                        get_pose_template_csv_path=Mock(return_value='unused.csv'),
                        create_pose_template_csv=Mock(), load_pose_templates=Mock(return_value=templates),
                        get_pose_rotations=Mock(return_value={}),
                        calculate_spine_rotations=Mock(return_value=(0, 0, 0, None)),
                        match_pose_template=Mock(side_effect=assessments),
                        draw_landmarks_on_image=draw,
                        VideoPreview=Mock(return_value=preview), show_session_summary=summary):
                    with patch.object(pose_analysis.cv2, 'VideoCapture', return_value=capture):
                        pose_analysis.run('model', 'video')
                session = summary.call_args.args[0]
                self.assertEqual(session.results(), ([('Arm', 'arm', 1, 90)], 90))
                self.assertEqual(draw.call_args_list[0].args[5:7], ([''], ['']))
                self.assertEqual(draw.call_args_list[1].args[5:7], (['Arm'], ['Adjust']))
                self.assertEqual(preview.close.call_count, 1)
                self.assertEqual(capture.release.call_count, 1)


if __name__ == '__main__':
    unittest.main()
