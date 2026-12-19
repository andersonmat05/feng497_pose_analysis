import tempfile
import unittest
from pathlib import Path

import numpy as np

from types import SimpleNamespace

from datasets import rehab24_6, ui_prmd
from datasets.common import (INDEX, Skeleton, check_handedness, empty_frames,
                             load_landmark_csv, save_landmark_csv)
from pose_io import LANDMARK_NAMES, LandmarkCsvRecorder
from pose_processing import get_pose_rotations


def kinect_pose(arms='t'):
  """Synthetic UI-PRMD Kinect frame (mm) of a subject facing the sensor.

  UI-PRMD axes (+x screen right, +y up, +z out of the screen) with the subject
  facing the viewer: left is +x, forward is +z. Built in mm; the adapter is told the unit.
  Returns parent-relative offsets of shape (1, 22, 3) like the dataset files.
  """
  left, up, forward = np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])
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
  return ui_prmd.kinect_to_skeleton(absolute, metres_per_unit=0.001)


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
    mirrored = ui_prmd.kinect_to_skeleton(absolute, axes=np.diag([1.0, -1.0, 1.0]),
                                          metres_per_unit=0.001)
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


UI_PRMD_ROOT = Path(__file__).resolve().parent / 'data' / 'raw' / 'ui_prmd'


@unittest.skipUnless((UI_PRMD_ROOT / 'Segmented Movements').exists(),
                     'UI-PRMD not downloaded to data/raw/ui_prmd')
class UiPrmdRealDataTests(unittest.TestCase):
  """Sanity checks on the real files; skipped when the dataset is absent."""

  @staticmethod
  def abduction_angle(skeleton, side):
    shoulder = skeleton.points[:, INDEX[f'{side}_shoulder']]
    elbow = skeleton.points[:, INDEX[f'{side}_elbow']]
    hip = skeleton.points[:, INDEX[f'{side}_hip']]
    a, b = elbow - shoulder, hip - shoulder
    cosine = np.sum(a * b, axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))

  def load(self, subject):
    recordings = [r for r in ui_prmd.find_recordings(UI_PRMD_ROOT)
                  if (r.movement, r.subject, r.episode, r.correct) == (7, subject, 1, True)]
    self.assertEqual(len(recordings), 1)
    return ui_prmd.load_recording(recordings[0]), recordings[0].arm

  def test_shoulder_abduction_moves_the_arm_from_table_4(self):
    for subject in (1, 7):
      skeleton, arm = self.load(subject)
      other = 'left' if arm == 'right' else 'right'
      moving = self.abduction_angle(skeleton, arm)
      resting = self.abduction_angle(skeleton, other)
      self.assertGreater(moving.max() - moving.min(), 100, subject)
      self.assertLess(resting.max() - resting.min(), 20, subject)

  def test_body_size_and_handedness_are_plausible(self):
    skeleton, _ = self.load(1)
    frame = skeleton.points[0]
    width = np.linalg.norm(frame[INDEX['left_shoulder']] - frame[INDEX['right_shoulder']])
    self.assertTrue(0.25 < width < 0.45, width)
    self.assertGreater(check_handedness(skeleton), 0.8)


from datasets import irds  # noqa: E402


def irds_raw_line(frame, left_wrist_y=0.0, right_wrist_y=0.0, state='Tracked'):
  """One RawData line of a subject facing the sensor (Kinect: subject's left is -x)."""
  joints = {name: (0.0, 0.0, 2.5) for name in irds.KINECT_V2_JOINTS}
  joints.update({
      'ShoulderLeft': (-0.18, 0.5, 2.5), 'ShoulderRight': (0.18, 0.5, 2.5),
      'ElbowLeft': (-0.2, 0.25, 2.5), 'ElbowRight': (0.2, 0.25, 2.5),
      'WristLeft': (-0.2, left_wrist_y, 2.5), 'WristRight': (0.2, right_wrist_y, 2.5),
      'HipLeft': (-0.1, 0.0, 2.5), 'HipRight': (0.1, 0.0, 2.5),
      'AnkleLeft': (-0.1, -0.8, 2.5), 'AnkleRight': (0.1, -0.8, 2.5),
      'FootLeft': (-0.1, -0.85, 2.35), 'FootRight': (0.1, -0.85, 2.35)})
  tuples = ','.join(f'({name},{state},{x},{y},{z},100,100)'
                    for name, (x, y, z) in joints.items())
  return f'{frame},2,{frame * 33},{tuples}\n'


class IrdsTests(unittest.TestCase):
  def write_raw(self, folder, name, wrist_heights):
    path = Path(folder) / 'RawData' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('Version0.1\n' + ''.join(
        irds_raw_line(i, right_wrist_y=y, state='Inferred' if i == 0 else 'Tracked')
        for i, y in enumerate(wrist_heights)))
    return path

  def test_filename_fields_and_skeleton(self):
    with tempfile.TemporaryDirectory() as folder:
      self.write_raw(folder, '303_18_4_10_1_stand.txt', [0.0, 0.5, 1.0, 0.5])
      (recording,) = irds.find_recordings(folder)
      self.assertEqual((recording.subject, recording.gesture, recording.repetition,
                        recording.position), (303, 4, 10, 'stand'))
      self.assertTrue(recording.correct)
      self.assertFalse(recording.patient)
      skeleton = irds.load_recording(recording)
    self.assertEqual(len(skeleton), 4)
    self.assertEqual(skeleton.meta['arm'], 'right')
    frame = skeleton.points[0]
    self.assertGreater(frame[INDEX['left_shoulder'], 0], frame[INDEX['right_shoulder'], 0])
    self.assertLess(frame[INDEX['left_shoulder'], 1], 0)           # up is -y
    self.assertGreater(check_handedness(skeleton), 0.99)
    self.assertEqual(skeleton.visibility[0, INDEX['left_shoulder']], 0.5)
    self.assertEqual(skeleton.visibility[1, INDEX['left_shoulder']], 1.0)
    self.assertTrue(np.isnan(skeleton.points[0, INDEX['left_pinky']]).all())

  def test_bilateral_movement_is_reported_as_both(self):
    points, visibility = empty_frames(3)
    for side in ('left', 'right'):
      points[:, INDEX[f'{side}_wrist'], 1] = [0.0, -0.5, -1.0]
    self.assertEqual(irds.moving_arm(Skeleton(points, visibility, 30)), 'both')


IRDS_ROOT = Path(__file__).resolve().parent / 'data' / 'raw' / 'irds'


@unittest.skipUnless((IRDS_ROOT / 'SkeletonData' / 'RawData').exists(),
                     'IRDS not downloaded to data/raw/irds')
class IrdsRealDataTests(unittest.TestCase):
  def test_real_file_is_metres_and_consistent(self):
    (recording,) = [r for r in irds.find_recordings(IRDS_ROOT)
                    if r.path.name == '303_18_4_10_1_stand.txt']
    skeleton = irds.load_recording(recording)
    frame = skeleton.points[0]
    width = np.linalg.norm(frame[INDEX['left_shoulder']] - frame[INDEX['right_shoulder']])
    self.assertTrue(0.25 < width < 0.45, width)
    self.assertGreater(check_handedness(skeleton), 0.8)
    # Gesture 4 ("left abduction" in the paper) moves the subject's right arm.
    self.assertEqual(skeleton.meta['arm'], 'right')


def mocap_pose(arms='t'):
  """Synthetic REHAB24-6 mocap frame (1, 26, 4): metres, y up, subject's left +x, facing +z."""
  left, up, forward = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
  hips = np.array([0.2, 1.0, -0.3])
  joints = {'Hips': hips, 'Spine': hips + 0.15 * up, 'Spine1': hips + 0.3 * up,
            'Neck': hips + 0.5 * up, 'Head': hips + 0.6 * up, 'Head_end': hips + 0.75 * up}
  for side, sign in (('Left', 1), ('Right', -1)):
    shoulder = hips + 0.45 * up + 0.18 * sign * left
    arm = {'t': sign * left, 'down': -up}[arms]
    hip = hips + 0.1 * sign * left
    joints.update({
        f'{side}Shoulder': hips + 0.42 * up + 0.05 * sign * left,
        f'{side}Arm': shoulder, f'{side}ForeArm': shoulder + 0.28 * arm,
        f'{side}Hand': shoulder + 0.53 * arm, f'{side}Hand_end': shoulder + 0.62 * arm,
        f'{side}UpLeg': hip, f'{side}Leg': hip - 0.45 * up, f'{side}Foot': hip - 0.9 * up,
        f'{side}ToeBase': hip - 0.97 * up + 0.12 * forward,
        f'{side}ToeBase_end': hip - 0.97 * up + 0.18 * forward})
  return np.array([[*joints[name], 1.0] for name in rehab24_6.MOCAP_JOINTS])[None]


SEGMENTATION_HEADER = ('video_id;repetition_number;exercise_id;person_id;first_frame;last_frame;'
                       'cam17_orientation;mocap_erroneous;exercise_subtype;lights_on;'
                       'extra_person_in_cam17;extra_person_in_cam18;correctness\n')


class Rehab246Tests(unittest.TestCase):
  def load(self, data):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'PM_000-30fps.npy'
      np.save(path, data)
      return rehab24_6.load_mocap(path)

  def test_t_pose_gives_zero_arm_rotations(self):
    rotations = get_pose_rotations(self.load(mocap_pose('t')).landmarks(0))
    for joint in ('l_sh', 'l_el', 'r_sh', 'r_el'):
      for angle in rotations[joint][:3]:
        self.assertAlmostEqual(angle, 0.0, places=4, msg=joint)

  def test_axes_units_and_sides(self):
    skeleton = self.load(mocap_pose('down'))
    frame = skeleton.points[0]
    self.assertLess(frame[INDEX['nose'], 1], frame[INDEX['left_hip'], 1])     # up is -y
    np.testing.assert_allclose((frame[INDEX['left_hip']] + frame[INDEX['right_hip']]) / 2,
                               0, atol=1e-9)
    width = np.linalg.norm(frame[INDEX['left_shoulder']] - frame[INDEX['right_shoulder']])
    self.assertAlmostEqual(width, 0.36)
    self.assertGreater(check_handedness(skeleton), 0.99)
    self.assertTrue(np.isnan(frame[INDEX['left_pinky']]).all())
    self.assertEqual(skeleton.visibility[0, INDEX['left_pinky']], 0.0)

  def test_wrong_array_shape_is_rejected(self):
    with self.assertRaises(ValueError):
      self.load(np.zeros((2, 22, 4)))

  def test_segmentation_rows(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'Segmentation.csv'
      path.write_text(SEGMENTATION_HEADER +
                      'PM_000;1;1;1;180;377;front;0;right arm;0;3;0;1\n'
                      'PM_100;2;2;4;10;50;half-profile;1;left arm;1;0;2;0\n')
      first, second = rehab24_6.read_segmentation(path)
      self.assertEqual(len(rehab24_6.read_segmentation(path, exercise=1)), 1)
    self.assertEqual((first.video_id, first.person, first.arm, first.correct),
                     ('PM_000', 1, 'right', True))
    self.assertEqual((first.view('Camera17'), first.view('Camera18')), ('front', 'side'))
    self.assertEqual(first.frames(), slice(180, 378))
    self.assertEqual(first.extra_person['Camera17'], 3)
    self.assertEqual((second.arm, second.correct, second.mocap_erroneous), ('left', False, True))
    self.assertEqual(second.view('Camera18'), 'half-profile')

  def test_tallest_person_in_the_image_is_selected_per_frame(self):
    def pose(value, top, bottom):
      return [SimpleNamespace(x=value, y=y, z=0.0, visibility=0.9)
              for y in np.linspace(top, bottom, len(LANDMARK_NAMES))]

    with tempfile.TemporaryDirectory() as folder:
      world_path, image_path = Path(folder) / 'world.csv', Path(folder) / 'image.csv'
      world, image = LandmarkCsvRecorder(world_path), LandmarkCsvRecorder(image_path)
      # Batch frames count from 1. Frame 1: a small and a tall person; 2: nobody; 3: one person.
      for frame, poses in ((1, [(1.0, 100, 300), (2.0, 50, 650)]), (3, [(3.0, 0, 10)])):
        for index, (value, top, bottom) in enumerate(poses):
          world.write(frame, frame * 33, index, pose(value, 0.0, 0.5))
          image.write(frame, frame * 33, index, pose(value, top, bottom))
      world.close()
      image.close()
      world_skeleton, image_skeleton = rehab24_6.load_mediapipe(world_path, image_path, 4)
    self.assertEqual(len(world_skeleton), 4)
    self.assertEqual(world_skeleton.points[0, 0, 0], 2.0)
    self.assertEqual(image_skeleton.points[0, -1, 1], 650.0)
    self.assertTrue(np.isnan(world_skeleton.points[1]).all())
    self.assertEqual(world_skeleton.points[2, 0, 0], 3.0)
    self.assertTrue(np.isnan(world_skeleton.points[3]).all())
    self.assertAlmostEqual(world_skeleton.visibility[2, 0], 0.9)


REHAB_ROOT = Path(__file__).resolve().parent / 'data' / 'raw' / 'rehab24_6'


@unittest.skipUnless((REHAB_ROOT / '3d_joints' / 'Ex1').exists(),
                     'REHAB24-6 not downloaded to data/raw/rehab24_6')
class Rehab246RealDataTests(unittest.TestCase):
  def test_ex1_mocap_is_metres_and_moves_the_right_arm(self):
    repetitions = [r for r in rehab24_6.read_segmentation(REHAB_ROOT / 'Segmentation.csv', 1)
                   if r.video_id == 'PM_000']
    skeleton = rehab24_6.load_mocap(rehab24_6.mocap_path(REHAB_ROOT, 1, 'PM_000'))
    self.assertGreater(len(skeleton), max(r.last_frame for r in repetitions))
    frame = skeleton.points[repetitions[0].first_frame]
    width = np.linalg.norm(frame[INDEX['left_shoulder']] - frame[INDEX['right_shoulder']])
    self.assertTrue(0.25 < width < 0.45, width)
    self.assertGreater(check_handedness(skeleton, repetitions[0].first_frame), 0.9)
    wrist_range = {side: np.ptp(skeleton.points[:, INDEX[f'{side}_wrist'], 1])
                   for side in ('left', 'right')}
    self.assertEqual({r.arm for r in repetitions}, {'right'})
    self.assertGreater(wrist_range['right'], wrist_range['left'])
