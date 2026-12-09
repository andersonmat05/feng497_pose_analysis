"""UI-PRMD (University of Idaho Physical Rehabilitation Movement Data) Kinect adapter.

Source: https://zenodo.org/records/23104965 (Vakanski et al., Data 2018, 3(1), 2).
Kinect files are comma separated, one frame per row, 66 values = 22 joints x 3.
The waist is absolute (Kinect origin) and every other joint is an offset in its
parent's local frame. Angles are degrees, (x, y, z) per joint.

Checked against the real files and the authors' MATLAB code (Animation.m in
``UI-PRMD Visualize.zip``) on 2026-12-09:
* positions are CENTIMETRES, not millimetres as the README says (shoulder
  width comes out 0.30–0.34 m, waist height ~0.8 m);
* local rotation is R = Rz(z) @ Ry(y) @ Rx(x) (``eulers_2_rot_matrix``), even
  though the paper says "YXZ";
* coordinates are right-handed (+x screen right, +y up, +z out of the screen).

Absolute positions are rebuilt with forward kinematics:
    R_global[j] = R_global[parent] @ R_local[j]
    p[j]        = p[parent] + R_global[parent] @ offset[j]
Animation.m does the same, except that it rotates the collars by the chest's
local rotation only. Over all correct m07–m10 recordings full FK gave a
steadier resting arm and a consistent torso/feet direction in every file
(handedness cosine >= 0.89 vs 0.23 with the Animation.m shortcut), so full FK
is used. In m07 the moving arm matches the paper's Table 4 (s07, s10 left).
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from datasets.common import INDEX, Skeleton, center_on_hips, empty_frames

FPS = 30.0
METRES_PER_UNIT = 0.01   # files are in centimetres

KINECT_JOINTS = (
    'waist', 'spine', 'chest', 'neck', 'head', 'head_tip',
    'left_collar', 'left_upper_arm', 'left_forearm', 'left_hand',
    'right_collar', 'right_upper_arm', 'right_forearm', 'right_hand',
    'left_upper_leg', 'left_lower_leg', 'left_foot', 'left_toes',
    'right_upper_leg', 'right_lower_leg', 'right_foot', 'right_toes')

KINECT_PARENTS = (
    None, 0, 1, 2, 3, 4,      # waist → spine → chest → neck → head → head tip
    2, 6, 7, 8,               # chest → left collar → upper arm → forearm → hand
    2, 10, 11, 12,            # chest → right collar → upper arm → forearm → hand
    0, 14, 15, 16,            # waist → left upper leg → lower leg → foot → toes
    0, 18, 19, 20)            # waist → right upper leg → lower leg → foot → toes

# A Kinect joint named after a bone sits at that bone's proximal end, so
# "upper arm" is the shoulder, "forearm" the elbow, "hand" the wrist.
KINECT_TO_MEDIAPIPE = {
    'head': 'nose',
    'left_upper_arm': 'left_shoulder', 'right_upper_arm': 'right_shoulder',
    'left_forearm': 'left_elbow', 'right_forearm': 'right_elbow',
    'left_hand': 'left_wrist', 'right_hand': 'right_wrist',
    'left_upper_leg': 'left_hip', 'right_upper_leg': 'right_hip',
    'left_lower_leg': 'left_knee', 'right_lower_leg': 'right_knee',
    'left_foot': 'left_ankle', 'right_foot': 'right_ankle',
    'left_toes': 'left_foot_index', 'right_toes': 'right_foot_index',
}

# UI-PRMD (Brekel) space: +x screen right, +y up, +z out of the screen.
# MediaPipe world: x image-right, y down, z away from the camera. Flipping y
# and z is a 180° turn about x (a proper rotation, no mirroring). Arm and
# spine angles are torso/pelvis-relative, so only handedness matters here.
KINECT_TO_MEDIAPIPE_AXES = np.diag([1.0, -1.0, -1.0])

MOVEMENTS = {
    1: 'deep_squat', 2: 'hurdle_step', 3: 'inline_lunge', 4: 'side_lunge',
    5: 'sit_to_stand', 6: 'standing_active_straight_leg_raise',
    7: 'standing_shoulder_abduction', 8: 'standing_shoulder_extension',
    9: 'standing_shoulder_internal_external_rotation', 10: 'standing_shoulder_scaption',
}
SHOULDER_MOVEMENTS = (7, 8, 9, 10)
# Table 4 of the paper: arm used in m07–m10.
LEFT_ARM_SUBJECTS = (7, 10)

FILE_PATTERN = re.compile(
    r'm(?P<movement>\d+)_s(?P<subject>\d+)(?:_e(?P<episode>\d+))?_'
    r'(?P<kind>positions|angles)(?P<incorrect>_inc)?\.txt$', re.IGNORECASE)


def _rx(angle):
  c, s = np.cos(angle), np.sin(angle)
  return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(angle):
  c, s = np.cos(angle), np.sin(angle)
  return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(angle):
  c, s = np.cos(angle), np.sin(angle)
  return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


_AXIS_ROTATIONS = {'x': _rx, 'y': _ry, 'z': _rz}


def euler_matrix(angles_deg, order='zyx'):
  """Build R = R_a @ R_b @ R_c for ``order`` 'abc'; angles are given as (x, y, z)."""
  radians = dict(zip('xyz', np.radians(np.asarray(angles_deg, dtype=float))))
  rotation = np.eye(3)
  for axis in order.lower():
    rotation = rotation @ _AXIS_ROTATIONS[axis](radians[axis])
  return rotation


def read_kinect_file(path):
  """Read a 66-column Kinect text file into an array of shape (frames, 22, 3)."""
  data = np.loadtxt(path, delimiter=',', ndmin=2)
  if data.shape[1] != 3 * len(KINECT_JOINTS):
    raise ValueError(f'{path}: expected {3 * len(KINECT_JOINTS)} columns, got {data.shape[1]}')
  return data.reshape(len(data), len(KINECT_JOINTS), 3)


def forward_kinematics(offsets, angles=None, euler_order='zyx'):
  """Turn parent-relative offsets (frames, 22, 3) into absolute positions.

  With ``angles`` None the offsets are only summed along the chain, which is
  correct only if the file's offsets are already expressed in world axes.
  """
  offsets = np.asarray(offsets, dtype=float)
  absolute = np.empty_like(offsets)
  for frame in range(len(offsets)):
    global_rotation = [None] * len(KINECT_JOINTS)
    for joint, parent in enumerate(KINECT_PARENTS):
      local = (np.eye(3) if angles is None
               else euler_matrix(angles[frame, joint], euler_order))
      if parent is None:
        absolute[frame, joint] = offsets[frame, joint]
        global_rotation[joint] = local
      else:
        absolute[frame, joint] = (absolute[frame, parent]
                                  + global_rotation[parent] @ offsets[frame, joint])
        global_rotation[joint] = global_rotation[parent] @ local
  return absolute


def kinect_to_skeleton(absolute, meta=None, axes=KINECT_TO_MEDIAPIPE_AXES, fps=FPS,
                       metres_per_unit=METRES_PER_UNIT):
  """Map absolute Kinect joints (frames, 22, 3) in file units to the common Skeleton."""
  absolute_m = np.asarray(absolute, dtype=float) * metres_per_unit @ np.asarray(axes).T
  points, visibility = empty_frames(len(absolute_m))
  for kinect_name, mediapipe_name in KINECT_TO_MEDIAPIPE.items():
    points[:, INDEX[mediapipe_name]] = absolute_m[:, KINECT_JOINTS.index(kinect_name)]
    visibility[:, INDEX[mediapipe_name]] = 1.0
  return Skeleton(center_on_hips(points), visibility, fps, dict(meta or {}))


@dataclass(frozen=True)
class Recording:
  movement: int
  subject: int
  episode: object          # int, or None for unsegmented recordings
  correct: bool
  sensor: str
  positions_path: Path
  angles_path: object      # Path or None

  @property
  def arm(self):
    if self.movement not in SHOULDER_MOVEMENTS:
      return None
    return 'left' if self.subject in LEFT_ARM_SUBJECTS else 'right'

  def meta(self):
    return {'dataset': 'ui_prmd', 'sensor': self.sensor, 'movement': self.movement,
            'exercise': MOVEMENTS.get(self.movement, f'm{self.movement:02d}'),
            'subject': self.subject, 'episode': self.episode, 'arm': self.arm,
            'label': 'correct' if self.correct else 'incorrect',
            'source': str(self.positions_path)}


def find_recordings(root, sensor='kinect'):
  """Find position files (with their angle files) under ``root`` for one sensor."""
  recordings = []
  for path in sorted(Path(root).rglob('*.txt')):
    match = FILE_PATTERN.search(path.name)
    if not match or match['kind'].lower() != 'positions':
      continue
    if sensor.lower() not in str(path).lower():
      continue
    angle_name = path.name.replace('positions', 'angles').replace('Positions', 'Angles')
    candidates = [path.with_name(angle_name)]
    if path.parent.name.lower() == 'positions':
      candidates.append(path.parent.parent / ('Angles' if path.parent.name == 'Positions'
                                              else 'angles') / angle_name)
    angles_path = next((candidate for candidate in candidates if candidate.exists()), None)
    recordings.append(Recording(
        movement=int(match['movement']), subject=int(match['subject']),
        episode=int(match['episode']) if match['episode'] else None,
        correct=match['incorrect'] is None, sensor=sensor.lower(),
        positions_path=path, angles_path=angles_path))
  return recordings


def load_recording(recording, euler_order='zyx', axes=KINECT_TO_MEDIAPIPE_AXES):
  """Load one Kinect recording into the common Skeleton format."""
  offsets = read_kinect_file(recording.positions_path)
  angles = read_kinect_file(recording.angles_path) if recording.angles_path else None
  if angles is not None and len(angles) != len(offsets):
    raise ValueError(f'{recording.positions_path}: {len(offsets)} position frames '
                     f'but {len(angles)} angle frames')
  absolute = forward_kinematics(offsets, angles, euler_order)
  return kinect_to_skeleton(absolute, recording.meta(), axes)
