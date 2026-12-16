import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pose_io import RECORDED_JOINTS
from pose_matching import assess_pose
from pose_processing import (calculate_spine_rotations, draw_landmarks_on_image,
                             draw_world_skeleton, get_pose_rotations, template_skeleton)


class PoseFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.arms = {joint: (0, 0, 0) for joint in RECORDED_JOINTS}
        self.spine = (180, 0, 180)
        self.target = {f'{joint}_{axis}': value
                       for joint, angles in {**self.arms, 'spine': self.spine}.items()
                       for axis, value in zip(('yaw', 'pitch', 'roll'), angles)}
        self.templates = [{'pose_id': 't_pose', 'rotations': self.target}]

    def assess(self):
        return assess_pose(self.arms, self.spine, self.templates)

    def test_lean_decreases_form_without_changing_identity(self):
        self.assertEqual(self.assess().score, 100)
        self.spine = (-179, 0, -179)
        self.assertEqual(self.assess().score, 100)
        self.spine = (160, 0, 180)
        mild = self.assess()
        self.spine = (145, 0, 180)
        strong = self.assess()
        self.assertEqual(strong.pose_id, 't_pose')
        self.assertLess(strong.score, mild.score)
        self.assertLess(mild.score, 100)
        self.assertIn('over your hips', strong.cue)

    def test_intentional_incline_and_twist(self):
        self.target['spine_pitch'] = 30
        self.spine = (180, 30, 180)
        self.assertEqual(self.assess().score, 100)
        self.spine = (180, 30, 140)
        self.assertLess(self.assess().score, 100)
        self.assertIn('turn', self.assess().cue)

    def test_correct_side_and_direction(self):
        self.arms['r_sh'] = (25, 0, 0)
        self.assertEqual(self.assess().cue, 'Raise your right arm')
        self.arms['l_el'] = (0, 45, 0)
        self.assertEqual(self.assess().cue, 'Straighten your left elbow')

    def test_reject_unknown_ambiguous_and_incomplete_frames(self):
        self.arms['l_sh'] = (90, 0, 0)
        self.assertIsNone(self.assess())
        self.arms['l_sh'] = (0, 0, float('nan'))
        self.assertIsNone(self.assess())
        self.arms['l_sh'] = (0, 0, 0)
        self.templates.append({'pose_id': 'other', 'rotations': dict(self.target)})
        self.assertIsNone(self.assess())
        self.templates.pop()
        self.spine = (None,) * 3
        self.assertIsNone(self.assess())

    def test_render_name_grade_and_cue(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detection = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
        with patch('pose_processing.cv2.putText') as draw:
            draw_landmarks_on_image(frame, detection, [], False, [('t_pose', 0.83)],
                                    ['T Pose'], ['Raise your right arm'])
        labels = [call.args[1] for call in draw.call_args_list]
        self.assertIn('T Pose', labels[0])
        self.assertIn('83/100', labels[0])
        self.assertEqual(labels[1], 'Raise your right arm')

    def test_empty_rest_label_and_cue_draw_no_coaching_panel(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detection = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
        with patch('pose_processing.cv2.putText') as text, \
                patch('pose_processing.cv2.rectangle') as rectangle:
            draw_landmarks_on_image(frame, detection, [], False, [('rest', 1.0)],
                                    [''], [''])
        text.assert_not_called()
        rectangle.assert_not_called()


class TemplateGuideTests(unittest.TestCase):
    def test_reconstructs_recorded_pose_and_draws_blue_guide(self):
        world = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=1.0)
                 for _ in range(33)]
        positions = {23: (0.2, 0, 0), 24: (-0.2, 0, 0),
                     11: (0.25, -0.5, 0), 12: (-0.25, -0.5, 0),
                     13: (0.5, -0.4, 0.1), 14: (-0.5, -0.45, -0.1),
                     15: (0.7, -0.6, 0.2), 16: (-0.7, -0.65, 0.0),
                     17: (0.71, -0.62, 0.2), 21: (0.71, -0.58, 0.3),
                     18: (-0.71, -0.67, 0.0), 22: (-0.71, -0.63, 0.1)}
        for index, position in positions.items():
            world[index].x, world[index].y, world[index].z = position
        rotations = get_pose_rotations(world)
        rotations['spine'] = calculate_spine_rotations(world)
        template = {'rotations': {f'{joint}_{axis}': value
                                  for joint, values in rotations.items()
                                  for axis, value in zip(('yaw', 'pitch', 'roll'), values)}}
        guide = template_skeleton(world, template)
        for index in (11, 12, 13, 14, 15, 16, 23, 24):
            np.testing.assert_allclose(guide[index], positions[index], atol=1e-6)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_world_skeleton(image, world, guide)
        self.assertTrue(np.any((image[:, :, 2] > 200) & (image[:, :, 0] == 0)))
        template['rotations']['l_sh_yaw'] = None
        self.assertIsNone(template_skeleton(world, template))
