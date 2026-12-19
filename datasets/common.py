"""Common skeleton format shared by MediaPipe output and every dataset adapter.

A ``Skeleton`` holds ``points`` with shape (frames, 33, 3) and ``visibility``
with shape (frames, 33). Points follow MediaPipe Pose world-landmark
conventions so that ``pose_processing.get_pose_rotations`` and
``calculate_spine_rotations`` run unchanged on any source:

* landmark order: MediaPipe Pose (see ``pose_io.LANDMARK_NAMES``);
* units: metres;
* origin: midpoint of the two hips;
* axes: x towards the camera image's right, y down, z away from the camera
  (right-handed). For a subject facing the camera the left shoulder has the
  larger x.

Landmarks a dataset does not provide are NaN with visibility 0.
"""
import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pose_io import LANDMARK_FIELDS, LANDMARK_NAMES, landmark_columns

NUM_LANDMARKS = len(LANDMARK_NAMES)
INDEX = {name: index for index, name in enumerate(LANDMARK_NAMES)}
LEFT_HIP, RIGHT_HIP = INDEX['left_hip'], INDEX['right_hip']
LEFT_SHOULDER, RIGHT_SHOULDER = INDEX['left_shoulder'], INDEX['right_shoulder']


@dataclass
class Skeleton:
  points: np.ndarray                 # (frames, 33, 3) metres, MediaPipe world axes
  visibility: np.ndarray             # (frames, 33) in [0, 1]
  fps: float
  meta: dict = field(default_factory=dict)

  def __post_init__(self):
    self.points = np.asarray(self.points, dtype=float)
    self.visibility = np.asarray(self.visibility, dtype=float)
    if self.points.ndim != 3 or self.points.shape[1:] != (NUM_LANDMARKS, 3):
      raise ValueError(f'points must be (frames, {NUM_LANDMARKS}, 3), got {self.points.shape}')
    if self.visibility.shape != self.points.shape[:2]:
      raise ValueError('visibility must be (frames, 33)')

  def __len__(self):
    return self.points.shape[0]

  def timestamps_ms(self):
    return [int(round(index * 1000.0 / self.fps)) for index in range(len(self))]

  def landmarks(self, frame):
    """Return one frame as MediaPipe-like landmark objects for pose_processing."""
    return [SimpleNamespace(x=float(x), y=float(y), z=float(z), visibility=float(v),
                            presence=float(v))
            for (x, y, z), v in zip(self.points[frame], self.visibility[frame])]


def drop_depth(skeleton):
  """Copy of a skeleton with z set to 0: angles become those seen in the picture."""
  points = skeleton.points.copy()
  points[:, :, 2] = 0.0
  return Skeleton(points, skeleton.visibility.copy(), skeleton.fps, dict(skeleton.meta))


def slice_frames(skeleton, frames):
  """The frames selected by a slice (or index array) as a new Skeleton."""
  return Skeleton(skeleton.points[frames], skeleton.visibility[frames], skeleton.fps,
                  dict(skeleton.meta))


def empty_frames(frames):
  """Return NaN points and zero visibility for ``frames`` frames."""
  return (np.full((frames, NUM_LANDMARKS, 3), np.nan),
          np.zeros((frames, NUM_LANDMARKS)))


def center_on_hips(points):
  """Translate every frame so the hip midpoint is the origin (as MediaPipe does)."""
  hip_mid = (points[:, LEFT_HIP] + points[:, RIGHT_HIP]) / 2.0
  return points - hip_mid[:, None, :]


def torso_forward(frame_points):
  """Return the subject's forward direction implied by a right-handed torso frame.

  With x from the right to the left shoulder and y from hips up to shoulders,
  z = x × y points out of the subject's chest. ``pose_processing`` builds its
  torso basis the same way, so a mirrored (left-handed) skeleton flips this.
  """
  left, right = frame_points[LEFT_SHOULDER], frame_points[RIGHT_SHOULDER]
  hip_mid = (frame_points[LEFT_HIP] + frame_points[RIGHT_HIP]) / 2.0
  up = (left + right) / 2.0 - hip_mid
  across = left - right
  forward = np.cross(across, up)
  length = np.linalg.norm(forward)
  return forward / length if np.isfinite(length) and length > 1e-9 else None


def check_handedness(skeleton, frame=0):
  """Return the cosine between torso-forward and the feet's heel/ankle→toe direction.

  Positive means left/right and axes are consistent (feet point forward).
  Returns None if the needed landmarks are missing.
  """
  points = skeleton.points[frame]
  forward = torso_forward(points)
  if forward is None:
    return None
  directions = []
  for ankle, toe in (('left_ankle', 'left_foot_index'), ('right_ankle', 'right_foot_index')):
    vector = points[INDEX[toe]] - points[INDEX[ankle]]
    if np.isfinite(vector).all():
      directions.append(vector)
  if not directions:
    return None
  foot = np.mean(directions, axis=0)
  # Only the horizontal part matters; remove the component along the torso's up axis.
  hip_mid = (points[LEFT_HIP] + points[RIGHT_HIP]) / 2.0
  up = (points[LEFT_SHOULDER] + points[RIGHT_SHOULDER]) / 2.0 - hip_mid
  up = up / np.linalg.norm(up)
  foot = foot - np.dot(foot, up) * up
  length = np.linalg.norm(foot)
  if not np.isfinite(length) or length < 1e-9:
    return None
  return float(np.dot(forward, foot / length))


def save_landmark_csv(skeleton, path):
  """Write a skeleton in the same CSV layout as pose_io.LandmarkCsvRecorder."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with open(path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['frame', 'timestamp', 'pose_index', 'low_visibility', *landmark_columns()])
    for index, timestamp in enumerate(skeleton.timestamps_ms()):
      row = [index + 1, timestamp, 0, 0]
      for point, visibility in zip(skeleton.points[index], skeleton.visibility[index]):
        row.extend('' if not math.isfinite(v) else round(float(v), 6) for v in point)
        row.append(round(float(visibility), 3))
      writer.writerow(row)


def load_landmark_csv(path, pose_index=0, fps=None):
  """Read a landmark CSV (MediaPipe batch output or a converted dataset) into a Skeleton."""
  points, visibility, timestamps = [], [], []
  with open(path, newline='') as file:
    for row in csv.DictReader(file):
      if int(row['pose_index']) != pose_index:
        continue
      timestamps.append(int(row['timestamp']))
      frame_points, frame_visibility = [], []
      for name in LANDMARK_NAMES:
        frame_points.append([float(row[f'{name}_{axis}']) if row[f'{name}_{axis}'] != ''
                             else np.nan for axis in LANDMARK_FIELDS[:3]])
        frame_visibility.append(float(row[f'{name}_visibility'] or 0))
      points.append(frame_points)
      visibility.append(frame_visibility)
  if fps is None:
    fps = (1000.0 * (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
           if len(timestamps) > 1 and timestamps[-1] > timestamps[0] else 30.0)
  points = np.array(points, dtype=float).reshape(-1, NUM_LANDMARKS, 3)
  visibility = np.array(visibility, dtype=float).reshape(-1, NUM_LANDMARKS)
  return Skeleton(points, visibility, fps, {'source': str(path)})
