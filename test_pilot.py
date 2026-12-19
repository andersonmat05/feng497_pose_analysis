import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets.common import LANDMARK_NAMES
from pilot import (CORRECT, ERROR_TYPES, REFERENCE_VIEW, icc_1_1, instruction_sheet,
                   make_protocol, parse_block_name)
from scripts import pilot as pilot_cli
from test_features_scoring import abduction

PLANE = {'abduction': 0.0, 'flexion': 90.0, 'extension': -90.0}
PEAK = {'abduction': 160.0, 'flexion': 160.0, 'extension': 55.0}


def repetition(exercise, label):
  kwargs = {'peaks': PEAK[exercise], 'plane': PLANE[exercise], 'seconds': 4.0}
  if label == 'incomplete_range':
    kwargs['peaks'] = PEAK[exercise] * 0.45
  elif label == 'trunk_lean':
    kwargs['lean'] = 25.0
  elif label == 'shoulder_elevation':
    kwargs['shrug'] = 0.09
  elif label == 'elbow_flexion':
    kwargs['elbow_bend'] = 60.0
  elif label == 'excessive_speed':
    kwargs['seconds'] = 1.2
  return abduction(**kwargs).points


def write_block(folder, block, seed):
  rng = np.random.default_rng(seed)
  rest = abduction(0, seconds=1.5).points
  world = np.concatenate([rest] + [np.concatenate([repetition(block.exercise, label), rest])
                                   for label in block.instructions])
  world = world + rng.normal(0, 0.003, world.shape)
  image = world * np.array([400, 400, 400]) + np.array([640, 360, 0])
  header = ['frame', 'timestamp', 'pose_index', 'low_visibility']
  for name in LANDMARK_NAMES:
    header += [f'{name}_x', f'{name}_y', f'{name}_z', f'{name}_visibility']
  for suffix, points in (('_landmarks.csv', world), ('_image_landmarks.csv', image)):
    with open(Path(folder) / f'{block.name}{suffix}', 'w', newline='') as file:
      writer = csv.writer(file)
      writer.writerow(header)
      for frame, frame_points in enumerate(points, start=1):
        values = np.column_stack([np.nan_to_num(frame_points), np.ones(len(frame_points))])
        writer.writerow([frame, frame * 33, 0, 0] + [f'{v:.5f}' for v in values.ravel()])


class ProtocolTests(unittest.TestCase):
  def test_protocol_matches_the_experimental_design(self):
    blocks = make_protocol('P01')
    self.assertEqual(len(blocks), 18)
    self.assertEqual(sum(len(b.instructions) for b in blocks), 180)
    combos = {(b.exercise, b.arm, b.view) for b in blocks}
    self.assertEqual(len(combos), 18)
    for block in blocks:
      self.assertEqual(block.instructions[:5], (CORRECT,) * 5)
      self.assertEqual(sorted(block.instructions[5:]), sorted(ERROR_TYPES))
    # Same participant → same order; another participant → (almost surely) another.
    self.assertEqual(make_protocol('P01'), blocks)
    self.assertNotEqual([b.name.split('_', 1)[1] for b in make_protocol('P02')],
                        [b.name.split('_', 1)[1] for b in blocks])
    self.assertIn('Blok 18/18', instruction_sheet(blocks))
    self.assertEqual(sum(b.reference_view for b in blocks), 6)

  def test_block_names(self):
    blocks = make_protocol('P07')
    self.assertEqual(parse_block_name(blocks[2].name, blocks), blocks[2])
    self.assertIsNone(parse_block_name('random_video', blocks))
    wrong = blocks[2].name.replace(blocks[2].view, 'frontal' if blocks[2].view != 'frontal'
                                   else 'lateral')
    with self.assertRaises(ValueError):
      parse_block_name(wrong, blocks)

  def test_icc(self):
    self.assertAlmostEqual(icc_1_1([[100, 100.5, 99.5], [120, 120.5, 119.5], [140, 140, 140]]),
                           1.0, delta=0.01)
    self.assertLess(icc_1_1([[100, 140, 120], [140, 100, 120]]), 0.1)
    self.assertTrue(math.isnan(icc_1_1([[1.0]])))


class PilotWorkflowTests(unittest.TestCase):
  def test_label_and_evaluate_synthetic_recordings(self):
    with tempfile.TemporaryDirectory() as folder:
      folder = Path(folder)
      landmarks = folder / 'mediapipe'
      landmarks.mkdir()
      for seed, participant in enumerate(('P01', 'P02')):
        blocks = make_protocol(participant)
        chosen = [b for b in blocks if b.arm == 'right' and b.view == REFERENCE_VIEW[b.exercise]]
        for block in chosen:
          write_block(landmarks, block, seed)
      self.assertEqual(pilot_cli.main(['protocol', 'P01', '--out', str(folder / 'sheets')]), 0)
      self.assertTrue((folder / 'sheets' / 'P01_protocol.md').exists())
      labels = folder / 'labels.csv'
      self.assertEqual(pilot_cli.main(['label', '--landmarks', str(landmarks),
                                       '--out', str(labels)]), 0)
      with open(labels, newline='') as file:
        rows = list(csv.DictReader(file))
      self.assertEqual(len(rows), 2 * 3 * 10)
      self.assertTrue(all(r['status'] == 'ok' for r in rows))
      self.assertEqual(pilot_cli.main(['label', '--landmarks', str(landmarks),
                                       '--out', str(labels)]), 1)       # no overwrite
      report = folder / 'report.md'
      self.assertEqual(pilot_cli.main(['evaluate', '--labels', str(labels), '--landmarks',
                                       str(landmarks), '--report', str(report)]), 0)
      text = report.read_text(encoding='utf-8')
      self.assertIn('60 tekrar (30 doğru)', text)
      self.assertIn('| abduction | önden (referans) | MediaPipe 2D | 20 |', text)
      self.assertIn('## Hata tipine göre', text)
      self.assertIn('ICC(1,1)', text)


if __name__ == '__main__':
  unittest.main()


class RecorderTests(unittest.TestCase):
  def test_records_one_file_per_block_without_overlay(self):
    import cv2
    from scripts.record_pilot import Recorder, draw_status
    with tempfile.TemporaryDirectory() as folder:
      recorder = Recorder('P01', folder, fps=30.0)
      first = recorder.block
      frame = np.full((240, 320, 3), 90, dtype=np.uint8)
      self.assertFalse(recorder.recording)
      recorder.toggle((320, 240))
      for _ in range(20):
        recorder.write(frame)
      recorder.next_rep(3)
      lines, label = recorder.status_lines()
      self.assertIn('Tekrar 4/10', lines[2])
      self.assertTrue(lines[3].startswith('● KAYIT'))
      shown = draw_status(frame, recorder, 1.0)
      self.assertEqual(shown.shape, (240, 320, 3))
      recorder.toggle((320, 240))
      self.assertEqual(recorder.block.number, first.number + 1)
      self.assertEqual(recorder.rep_index, 0)
      path = Path(folder) / f'{first.name}.mp4'
      self.assertEqual(recorder.saved, [path])
      video = cv2.VideoCapture(str(path))
      self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), 20)
      ok, saved = video.read()
      video.release()
      self.assertTrue(ok)
      self.assertLess(abs(int(saved.mean()) - 90), 3)      # camera image only
      recorder.previous_block()
      self.assertEqual(recorder.block, first)
