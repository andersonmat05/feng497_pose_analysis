import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pose_batch import collect_videos, is_low_visibility, process_frames
from pose_io import LANDMARK_NAMES, LandmarkCsvRecorder, PoseCsvRecorder, landmark_columns


def make_pose(visibility=0.9, offset=0.0):
  return [SimpleNamespace(x=offset + i * 0.01, y=-i * 0.02, z=i * 0.001,
                          visibility=visibility, presence=visibility)
          for i in range(len(LANDMARK_NAMES))]


class FakeDetector:
  def __init__(self, results):
    self.results = list(results)
    self.timestamps = []

  def detect_for_video(self, image, timestamp_ms):
    self.timestamps.append(timestamp_ms)
    return self.results.pop(0)


def frames(count):
  return [(i + 1, i * 33, np.zeros((8, 8, 3), np.uint8)) for i in range(count)]


class LandmarkCsvTests(unittest.TestCase):
  def test_header_has_33_landmarks_with_four_fields(self):
    self.assertEqual(len(LANDMARK_NAMES), 33)
    self.assertEqual(len(landmark_columns()), 33 * 4)
    self.assertEqual(landmark_columns()[:4],
                     ['nose_x', 'nose_y', 'nose_z', 'nose_visibility'])

  def test_row_round_trips_raw_values(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'out.csv'
      recorder = LandmarkCsvRecorder(path)
      recorder.write(7, 231, 0, make_pose(0.75), low_visibility=True)
      recorder.close()
      with open(path, newline='') as file:
        rows = list(csv.DictReader(file))
    self.assertEqual(len(rows), 1)
    row = rows[0]
    self.assertEqual((row['frame'], row['timestamp'], row['pose_index'],
                      row['low_visibility']), ('7', '231', '0', '1'))
    self.assertAlmostEqual(float(row['left_shoulder_x']), 0.11)
    self.assertAlmostEqual(float(row['left_shoulder_y']), -0.22)
    self.assertAlmostEqual(float(row['right_foot_index_visibility']), 0.75)

  def test_wrong_landmark_count_is_rejected(self):
    with tempfile.TemporaryDirectory() as folder:
      recorder = LandmarkCsvRecorder(Path(folder) / 'out.csv')
      try:
        with self.assertRaises(ValueError):
          recorder.write(1, 0, 0, make_pose()[:10])
      finally:
        recorder.close()


class ProcessFramesTests(unittest.TestCase):
  def run_frames(self, results):
    with tempfile.TemporaryDirectory() as folder:
      rotation_path = Path(folder) / 'rot.csv'
      landmark_path = Path(folder) / 'lm.csv'
      rotations = PoseCsvRecorder(rotation_path)
      landmarks = LandmarkCsvRecorder(landmark_path)
      detector = FakeDetector(results)
      summary = process_frames(frames(len(results)), detector, rotations, landmarks)
      rotations.close()
      landmarks.close()
      with open(rotation_path, newline='') as file:
        rotation_rows = list(csv.DictReader(file))
      with open(landmark_path, newline='') as file:
        landmark_rows = list(csv.DictReader(file))
    return summary, rotation_rows, landmark_rows, detector

  def test_every_detection_is_recorded_and_frames_without_pose_are_counted(self):
    results = [SimpleNamespace(pose_world_landmarks=[make_pose()]),
               SimpleNamespace(pose_world_landmarks=[]),
               SimpleNamespace(pose_world_landmarks=[make_pose(), make_pose(offset=1)])]
    summary, rotation_rows, landmark_rows, detector = self.run_frames(results)
    self.assertEqual(summary, {'frames': 3, 'frames_with_pose': 2, 'rotation_rows': 3})
    self.assertEqual([(r['frame'], r['pose_index']) for r in landmark_rows],
                     [('1', '0'), ('3', '0'), ('3', '1')])
    self.assertEqual(len(rotation_rows), 3)
    self.assertEqual(detector.timestamps, [0, 33, 66])

  def test_low_visibility_pose_keeps_landmarks_but_skips_rotations(self):
    summary, rotation_rows, landmark_rows, _ = self.run_frames(
        [SimpleNamespace(pose_world_landmarks=[make_pose(visibility=0.2)])])
    self.assertEqual(summary['rotation_rows'], 0)
    self.assertEqual(rotation_rows, [])
    self.assertEqual(landmark_rows[0]['low_visibility'], '1')

  def test_low_visibility_rule_matches_gui(self):
    pose = make_pose()
    pose[13].visibility = 0.1
    self.assertFalse(is_low_visibility(pose))
    pose[24].visibility = 0.1
    self.assertTrue(is_low_visibility(pose))


class ImageLandmarkTests(unittest.TestCase):
  def test_image_landmarks_are_written_in_pixels_next_to_world_landmarks(self):
    image_pose = [SimpleNamespace(x=0.5, y=0.25, z=-0.1, visibility=0.8)
                  for _ in LANDMARK_NAMES]
    results = [SimpleNamespace(pose_world_landmarks=[make_pose()], pose_landmarks=[image_pose])]
    with tempfile.TemporaryDirectory() as folder:
      paths = [Path(folder) / name for name in ('rot.csv', 'lm.csv', 'img.csv')]
      rotations = PoseCsvRecorder(paths[0])
      world = LandmarkCsvRecorder(paths[1])
      image = LandmarkCsvRecorder(paths[2], scale=(1920, 1080, 1920))
      process_frames(frames(1), FakeDetector(results), rotations, world, image)
      for recorder in (rotations, world, image):
        recorder.close()
      with open(paths[2], newline='') as file:
        (row,) = list(csv.DictReader(file))
    self.assertAlmostEqual(float(row['nose_x']), 960.0)
    self.assertAlmostEqual(float(row['nose_y']), 270.0)
    self.assertAlmostEqual(float(row['nose_z']), -192.0)
    self.assertAlmostEqual(float(row['nose_visibility']), 0.8)
    self.assertEqual(row['pose_index'], '0')


class CollectVideosTests(unittest.TestCase):
  def test_folder_is_expanded_to_sorted_videos_only(self):
    with tempfile.TemporaryDirectory() as folder:
      folder = Path(folder)
      for name in ('b.mp4', 'a.MOV', 'notes.txt'):
        (folder / name).touch()
      videos = collect_videos([folder, folder / 'b.mp4'])
    self.assertEqual([v.name for v in videos], ['a.MOV', 'b.mp4'])

  def test_missing_input_raises(self):
    with self.assertRaises(FileNotFoundError):
      collect_videos(['does-not-exist.mp4'])


if __name__ == '__main__':
  unittest.main()
