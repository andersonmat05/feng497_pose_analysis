import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets import ui_prmd
from datasets.common import (INDEX, Skeleton, check_handedness, empty_frames,
                             load_landmark_csv, save_landmark_csv)
from pose_processing import get_pose_rotations


def kinect_pose(arms='t'):
  """Synthetic UI-PRMD Kinect frame (mm) of a subject facing the sensor.

  Kinect camera space: subject's left is -x, up is +y, subject's forward is -z.
  Returns parent-relative offsets of shape (1, 22, 3) like the dataset files.
  """
  left, up, forward = np.array([-1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, -1])
  base = np.array([0.0, 900.0, 2500.0])
  joints = {'waist': base, 'spine': base + 150 * up, 'chest': base + 300 * up,
            'neck': base + 450 * up, 'head': base + 550 * up, 'head_tip': base + 650 * up}
  for side, sign in (('left', 1), ('right', -1)):
    shoulder = joints['chest'] + 180 * sign * left + 120 * up
    arm = {'t': sign * left, 'down': -up, 'forward': forward}[arms]
    hip = base + 100 * sign * left - 50 * up
    joints.update({
        f'{side}_collar': joints['chest'] + 30 * sign * left + 100 * up,
        f'{side}_upper_arm': shoulder,
        f'{side}_forearm': shoulder + 280 * arm,
        f'{side}_hand': shoulder + 530 * arm,
        f'{side}_upper_leg': hip,
        f'{side}_lower_leg': hip - 420 * up,
        f'{side}_foot': hip - 830 * up,
        f'{side}_toes': hip - 880 * up + 150 * forward})
  absolute = np.array([joints[name] for name in ui_prmd.KINECT_JOINTS])
  offsets = absolute.copy()
  for joint, parent in enumerate(ui_prmd.KINECT_PARENTS):
    if parent is not None:
      offsets[joint] = absolute[joint] - absolute[parent]
  return offsets[None]


def convert(arms):
  offsets = kinect_pose(arms)
  absolute = ui_prmd.forward_kinematics(offsets, np.zeros_like(offsets))
  return ui_prmd.kinect_to_skeleton(absolute)


class CommonSkeletonTests(unittest.TestCase):
  def test_shape_is_validated(self):
    with self.assertRaises(ValueError):
      Skeleton(np.zeros((2, 22, 3)), np.zeros((2, 22)), 30)

  def test_csv_round_trip_keeps_missing_points_missing(self):
    points, visibility = empty_frames(3)
    points[:, INDEX['left_shoulder']] = [0.1, -0.4, 0.05]
    visibility[:, INDEX['left_shoulder']] = 1
    skeleton = Skeleton(points, visibility, 30.0)
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'skeleton.csv'
      save_landmark_csv(skeleton, path)
      loaded = load_landmark_csv(path)
    self.assertEqual(len(loaded), 3)
    np.testing.assert_allclose(loaded.points[:, INDEX['left_shoulder']], points[:, 11])
    self.assertTrue(np.isnan(loaded.points[:, INDEX['nose']]).all())
    self.assertAlmostEqual(loaded.fps, 30.0, places=0)


class UiPrmdTPoseTests(unittest.TestCase):
  """If these fail, axes or left/right are wrong in the adapter."""

  def test_t_pose_gives_zero_arm_rotations(self):
    rotations = get_pose_rotations(convert('t').landmarks(0))
    for joint in ('l_sh', 'l_el', 'r_sh', 'r_el'):
      for angle in rotations[joint][:3]:
        self.assertAlmostEqual(angle, 0.0, places=4, msg=joint)

  def test_arms_down_are_mirrored_90_degree_rotations(self):
    rotations = get_pose_rotations(convert('down').landmarks(0))
    left_yaw, right_yaw = rotations['l_sh'][0], rotations['r_sh'][0]
    self.assertAlmostEqual(abs(left_yaw), 90.0, places=4)
    self.assertAlmostEqual(left_yaw, -right_yaw, places=4)
    self.assertAlmostEqual(rotations['l_el'][0], 0.0, places=4)

  def test_left_and_right_follow_mediapipe_world_axes(self):
    skeleton = convert('t')
    frame = skeleton.points[0]
    # Subject faces the camera: left shoulder on image right (+x), head up (-y).
    self.assertGreater(frame[INDEX['left_shoulder'], 0], frame[INDEX['right_shoulder'], 0])
    self.assertLess(frame[INDEX['nose'], 1], frame[INDEX['left_hip'], 1])
    # Toes point towards the camera, which is -z in MediaPipe.
    self.assertLess(frame[INDEX['left_foot_index'], 2], frame[INDEX['left_ankle'], 2])
    self.assertGreater(check_handedness(skeleton), 0.99)

  def test_hips_are_the_origin_and_units_are_metres(self):
    frame = convert('t').points[0]
    np.testing.assert_allclose((frame[INDEX['left_hip']] + frame[INDEX['right_hip']]) / 2,
                               0, atol=1e-9)
    width = np.linalg.norm(frame[INDEX['left_shoulder']] - frame[INDEX['right_shoulder']])
    self.assertAlmostEqual(width, 0.36)

  def test_mirrored_axes_are_caught_by_handedness_check(self):
    offsets = kinect_pose('t')
    absolute = ui_prmd.forward_kinematics(offsets, np.zeros_like(offsets))
    mirrored = ui_prmd.kinect_to_skeleton(absolute, axes=np.diag([1.0, -1.0, 1.0]))
    self.assertLess(check_handedness(mirrored), -0.99)


class ForwardKinematicsTests(unittest.TestCase):
  def test_zero_angles_sum_offsets_along_the_chain(self):
    offsets = kinect_pose('t')
    absolute = ui_prmd.forward_kinematics(offsets, np.zeros_like(offsets))
    hand = ui_prmd.KINECT_JOINTS.index('left_hand')
    chain = [hand]
    while ui_prmd.KINECT_PARENTS[chain[-1]] is not None:
      chain.append(ui_prmd.KINECT_PARENTS[chain[-1]])
    np.testing.assert_allclose(absolute[0, hand], offsets[0, chain].sum(axis=0))

  def test_parent_rotation_turns_child_offsets(self):
    offsets = np.zeros((1, 22, 3))
    upper_arm = ui_prmd.KINECT_JOINTS.index('left_upper_arm')
    forearm = ui_prmd.KINECT_JOINTS.index('left_forearm')
    offsets[0, forearm] = [100, 0, 0]
    angles = np.zeros((1, 22, 3))
    angles[0, upper_arm] = [0, 0, 90]          # 90° about z
    absolute = ui_prmd.forward_kinematics(offsets, angles)
    np.testing.assert_allclose(absolute[0, forearm] - absolute[0, upper_arm],
                               [0, 100, 0], atol=1e-9)

  def test_euler_order(self):
    angles = (10, 20, 30)
    expected = (ui_prmd._ry(np.radians(20)) @ ui_prmd._rx(np.radians(10))
                @ ui_prmd._rz(np.radians(30)))
    np.testing.assert_allclose(ui_prmd.euler_matrix(angles, 'yxz'), expected)


class FindRecordingsTests(unittest.TestCase):
  def test_files_are_paired_and_labelled(self):
    with tempfile.TemporaryDirectory() as root:
      root = Path(root)
      row = ','.join(['0'] * 66)
      for folder, name in (
          ('Segmented Movements/Kinect/Positions', 'm07_s03_e05_positions.txt'),
          ('Segmented Movements/Kinect/Angles', 'm07_s03_e05_angles.txt'),
          ('Incorrect Segmented Movements/Kinect/Positions', 'm07_s10_e01_positions_inc.txt'),
          ('Incorrect Segmented Movements/Kinect/Angles', 'm07_s10_e01_angles_inc.txt'),
          ('Segmented Movements/Vicon/Positions', 'm07_s03_e05_positions.txt')):
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / name).write_text(row + '\n' + row + '\n')
      recordings = ui_prmd.find_recordings(root)
      self.assertEqual(len(recordings), 2)
      correct, incorrect = sorted(recordings, key=lambda r: r.correct, reverse=True)
      self.assertEqual((correct.movement, correct.subject, correct.episode, correct.arm),
                       (7, 3, 5, 'right'))
      self.assertTrue(correct.correct)
      self.assertFalse(incorrect.correct)
      self.assertEqual(incorrect.arm, 'left')
      self.assertIsNotNone(incorrect.angles_path)
      skeleton = ui_prmd.load_recording(correct)
      self.assertEqual(len(skeleton), 2)
      self.assertEqual(skeleton.meta['label'], 'correct')
      self.assertEqual(skeleton.meta['exercise'], 'standing_shoulder_abduction')


if __name__ == '__main__':
  unittest.main()
