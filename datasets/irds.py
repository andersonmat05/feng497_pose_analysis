"""IntelliRehabDS (IRDS) adapter: Kinect One skeletons → common MediaPipe format.

Source: https://zenodo.org/records/4610859 (Miron et al., Data 2021, 6(5), 46);
only ``SkeletonData.zip`` is needed. Each repetition is one file named
``SubjectID_DateID_Gesture_Repetition_CorrectLabel_Position.txt``.

* ``RawData``: a ``Version0.1`` header, then per frame ``frame, body, time_ms``
  followed by 25 ``(Joint, TrackedState, x, y, z, u, v)`` tuples.
* ``Simplified``: the same frames, 75 comma-separated 3D values.

Checked on the real files (2026-12-10): coordinates are metres in Kinect
camera space (+x to the sensor's left, +y up, +z away from the sensor), joint
names are the subject's own left/right (the torso/feet handedness check is
positive in every sampled file and subjects face the camera). Tracked states
are ``Tracked`` and ``Inferred``.

The paper's gesture names say "left" for 0/2/4 and "right" for 1/3/5, but in
the data gesture 4 moves the subject's right wrist (Kinect ``WristRight``) and
gesture 5 the left one, so the names appear to be from the viewer's side. The
exercising arm is therefore measured from the data (``moving_arm``) instead of
being taken from the label.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from datasets.common import INDEX, Skeleton, center_on_hips, empty_frames

FPS = 30.0

KINECT_V2_JOINTS = (
    'SpineBase', 'SpineMid', 'Neck', 'Head', 'ShoulderLeft', 'ElbowLeft', 'WristLeft',
    'HandLeft', 'ShoulderRight', 'ElbowRight', 'WristRight', 'HandRight', 'HipLeft',
    'KneeLeft', 'AnkleLeft', 'FootLeft', 'HipRight', 'KneeRight', 'AnkleRight', 'FootRight',
    'SpineShoulder', 'HandTipLeft', 'ThumbLeft', 'HandTipRight', 'ThumbRight')

KINECT_V2_TO_MEDIAPIPE = {
    'Head': 'nose',
    'ShoulderLeft': 'left_shoulder', 'ShoulderRight': 'right_shoulder',
    'ElbowLeft': 'left_elbow', 'ElbowRight': 'right_elbow',
    'WristLeft': 'left_wrist', 'WristRight': 'right_wrist',
    'HandTipLeft': 'left_index', 'HandTipRight': 'right_index',
    'ThumbLeft': 'left_thumb', 'ThumbRight': 'right_thumb',
    'HipLeft': 'left_hip', 'HipRight': 'right_hip',
    'KneeLeft': 'left_knee', 'KneeRight': 'right_knee',
    'AnkleLeft': 'left_ankle', 'AnkleRight': 'right_ankle',
    'FootLeft': 'left_foot_index', 'FootRight': 'right_foot_index',
}

# Kinect camera space → MediaPipe world (x image-right, y down, z away): a
# 180° turn about z, no mirroring.
KINECT_V2_TO_MEDIAPIPE_AXES = np.diag([-1.0, -1.0, 1.0])

TRACKING_VISIBILITY = {'Tracked': 1.0, 'Inferred': 0.5, 'NotTracked': 0.0}

# Paper names (viewer's side, see module docstring) and the proposal exercise.
GESTURES = {
    0: ('elbow_flexion', None), 1: ('elbow_flexion', None),
    2: ('shoulder_flexion', 'flexion'), 3: ('shoulder_flexion', 'flexion'),
    4: ('shoulder_abduction', 'abduction'), 5: ('shoulder_abduction', 'abduction'),
    6: ('shoulder_forward_elevation_bilateral', 'flexion'),
    7: ('side_tap', None), 8: ('side_tap', None),
}
PATIENT_IDS = range(200, 300)

FILE_PATTERN = re.compile(
    r'^(?P<subject>\d+)_(?P<date>\d+)_(?P<gesture>\d)_(?P<repetition>\d+)_'
    r'(?P<label>\d)_(?P<position>[A-Za-z-]+)\.txt$')
TUPLE_PATTERN = re.compile(r'\((\w+),(\w+),([^,]+),([^,]+),([^,]+),[^,]+,[^)]+\)')


@dataclass(frozen=True)
class Recording:
  subject: int
  date: int
  gesture: int
  repetition: int
  label: int              # 1 correct, 2 incorrect, 3 unusable (excluded by the paper)
  position: str           # stand, chair, wheelchair, sit, Stand-frame
  path: Path

  @property
  def correct(self):
    return self.label == 1

  @property
  def patient(self):
    return self.subject in PATIENT_IDS

  def meta(self):
    movement, exercise = GESTURES.get(self.gesture, (f'g{self.gesture}', None))
    return {'dataset': 'irds', 'sensor': 'kinect_v2', 'movement': self.gesture,
            'exercise': exercise or movement, 'subject': self.subject,
            'episode': self.repetition, 'position': self.position,
            'group': 'patient' if self.patient else 'healthy',
            'label': {1: 'correct', 2: 'incorrect'}.get(self.label, 'unusable'),
            'source': str(self.path)}


def find_recordings(root, kind='RawData'):
  """List the files of one folder kind (RawData keeps tracking states)."""
  recordings = []
  for path in sorted(Path(root).rglob('*.txt')):
    if path.parent.name != kind:
      continue
    match = FILE_PATTERN.match(path.name)
    if not match:
      continue
    recordings.append(Recording(
        subject=int(match['subject']), date=int(match['date']),
        gesture=int(match['gesture']), repetition=int(match['repetition']),
        label=int(match['label']), position=match['position'], path=path))
  return recordings


def read_raw_file(path):
  """Return positions (frames, 25, 3) in metres and visibility (frames, 25)."""
  positions, visibility = [], []
  with open(path) as file:
    for line in file:
      tuples = TUPLE_PATTERN.findall(line)
      if not tuples:
        continue
      if len(tuples) != len(KINECT_V2_JOINTS):
        raise ValueError(f'{path}: expected 25 joints, got {len(tuples)}')
      frame_positions = np.full((len(KINECT_V2_JOINTS), 3), np.nan)
      frame_visibility = np.zeros(len(KINECT_V2_JOINTS))
      for name, state, x, y, z in tuples:
        joint = KINECT_V2_JOINTS.index(name)
        frame_positions[joint] = (float(x), float(y), float(z))
        frame_visibility[joint] = TRACKING_VISIBILITY.get(state, 0.0)
      positions.append(frame_positions)
      visibility.append(frame_visibility)
  return np.array(positions).reshape(-1, 25, 3), np.array(visibility).reshape(-1, 25)


def read_simplified_file(path):
  data = np.loadtxt(path, delimiter=',', ndmin=2)
  if data.shape[1] != 75:
    raise ValueError(f'{path}: expected 75 columns, got {data.shape[1]}')
  positions = data.reshape(len(data), 25, 3)
  return positions, np.ones(positions.shape[:2])


def kinect_v2_to_skeleton(positions, visibility, meta=None, axes=KINECT_V2_TO_MEDIAPIPE_AXES,
                          fps=FPS):
  positions = np.asarray(positions, dtype=float) @ np.asarray(axes).T
  points, vis = empty_frames(len(positions))
  for kinect_name, mediapipe_name in KINECT_V2_TO_MEDIAPIPE.items():
    joint = KINECT_V2_JOINTS.index(kinect_name)
    points[:, INDEX[mediapipe_name]] = positions[:, joint]
    vis[:, INDEX[mediapipe_name]] = visibility[:, joint]
  return Skeleton(center_on_hips(points), vis, fps, dict(meta or {}))


def moving_arm(skeleton):
  """'left' or 'right': the wrist with the larger vertical range, or 'both' if similar."""
  ranges = {side: np.nanmax(skeleton.points[:, INDEX[f'{side}_wrist'], 1])
            - np.nanmin(skeleton.points[:, INDEX[f'{side}_wrist'], 1])
            for side in ('left', 'right')}
  low, high = sorted(ranges.values())
  if high > 0 and low / high > 0.5:
    return 'both'
  return max(ranges, key=ranges.get)


def load_recording(recording):
  if recording.path.parent.name == 'RawData':
    positions, visibility = read_raw_file(recording.path)
  else:
    positions, visibility = read_simplified_file(recording.path)
  skeleton = kinect_v2_to_skeleton(positions, visibility, recording.meta())
  skeleton.meta['arm'] = moving_arm(skeleton)
  return skeleton
