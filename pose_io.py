import csv
import math
from pathlib import Path


RECORDED_JOINTS = ('l_sh', 'l_el', 'r_sh', 'r_el')


def get_csv_path(video_source, cap_source):
  """Return the output CSV path for a video file or camera source."""
  if isinstance(cap_source, int):
    return 'webcam.csv'
  video_path = Path(video_source)
  return video_path.with_name(f'{video_path.stem}_data.csv')


def get_pose_template_csv_path():
  """Return the input path for the pose-label CSV template."""
  return 'pose_templates.csv'


def _rotation_columns():
  columns = []
  for joint in RECORDED_JOINTS:
    columns.extend([f'{joint}_yaw', f'{joint}_pitch', f'{joint}_roll'])
  columns.extend(['spine_yaw', 'spine_pitch', 'spine_roll'])
  return columns


def create_pose_template_csv(path):
  """Create a header-only pose-label CSV without overwriting existing labels."""
  try:
    with open(path, mode='x', newline='') as file:
      csv.writer(file).writerow(['pose_id', 'name', *_rotation_columns()])
  except FileExistsError:
    return False
  return True


def load_pose_templates(path):
  """Read pose IDs and their finite rotation values from a template CSV."""
  with open(path, newline='', encoding='utf-8-sig') as file:
    reader = csv.DictReader(file)
    required_columns = {'pose_id', 'name', *_rotation_columns()}
    missing_columns = required_columns.difference(reader.fieldnames or ())
    if missing_columns:
      raise ValueError(f"Pose template is missing columns: {', '.join(sorted(missing_columns))}")

    templates = []
    for row in reader:
      pose_id = (row.get('pose_id') or '').strip()
      if not pose_id:
        continue
      templates.append({
          'pose_id': pose_id,
          'name': (row.get('name') or '').strip(),
          'rotations': {column: _finite_angle(row.get(column))
                        for column in _rotation_columns()},
      })
    return templates


def _finite_angle(value):
  if value is None or not str(value).strip():
    return None
  try:
    angle = float(value)
  except (TypeError, ValueError):
    return None
  return angle if math.isfinite(angle) else None


class PoseCsvRecorder:
  """Write labeled joint rotations to a CSV file."""

  def __init__(self, path):
    self.file = open(path, mode='w', newline='')
    self.writer = csv.writer(self.file)
    self.writer.writerow(['frame', 'timestamp', *_rotation_columns()])

  def write(self, frame_count, timestamp_ms, rotations, spine_rotations):
    row = [frame_count, timestamp_ms]
    for joint in RECORDED_JOINTS:
      yaw, pitch, roll, _ = rotations[joint]
      row.extend([yaw, pitch, roll])
    row.extend(spine_rotations[:3])
    self.writer.writerow(row)

  def close(self):
    self.file.close()

# MediaPipe Pose landmark order (33 points).
LANDMARK_NAMES = (
    'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer', 'right_eye_inner',
    'right_eye', 'right_eye_outer', 'left_ear', 'right_ear', 'mouth_left',
    'mouth_right', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_pinky', 'right_pinky', 'left_index',
    'right_index', 'left_thumb', 'right_thumb', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'left_heel',
    'right_heel', 'left_foot_index', 'right_foot_index')

LANDMARK_FIELDS = ('x', 'y', 'z', 'visibility')


def get_landmark_csv_path(video_path, output_dir=None):
  """Return the raw-landmark CSV path for a video file."""
  video_path = Path(video_path)
  folder = Path(output_dir) if output_dir else video_path.parent
  return folder / f'{video_path.stem}_landmarks.csv'


def get_image_landmark_csv_path(video_path, output_dir=None):
  """Return the image-landmark (pixel) CSV path for a video file."""
  video_path = Path(video_path)
  folder = Path(output_dir) if output_dir else video_path.parent
  return folder / f'{video_path.stem}_image_landmarks.csv'


def landmark_columns():
  columns = []
  for name in LANDMARK_NAMES:
    columns.extend(f'{name}_{field}' for field in LANDMARK_FIELDS)
  return columns


class LandmarkCsvRecorder:
  """Write raw MediaPipe landmarks per frame and pose.

  World landmarks are written as they are (metres, hip-centred). For image
  landmarks pass ``scale=(width, height, width)`` to turn MediaPipe's
  normalised coordinates into pixels (z uses the same scale as x).
  """

  def __init__(self, path, scale=(1.0, 1.0, 1.0)):
    self.scale = tuple(float(value) for value in scale)
    self.file = open(path, mode='w', newline='')
    self.writer = csv.writer(self.file)
    self.writer.writerow(['frame', 'timestamp', 'pose_index', 'low_visibility',
                          *landmark_columns()])

  def write(self, frame_count, timestamp_ms, pose_index, world_landmarks,
            low_visibility=False):
    if len(world_landmarks) != len(LANDMARK_NAMES):
      raise ValueError(f'Expected {len(LANDMARK_NAMES)} landmarks, '
                       f'got {len(world_landmarks)}')
    row = [frame_count, timestamp_ms, pose_index, int(bool(low_visibility))]
    sx, sy, sz = self.scale
    for landmark in world_landmarks:
      row.extend((landmark.x * sx, landmark.y * sy, landmark.z * sz, landmark.visibility))
    self.writer.writerow(row)

  def close(self):
    self.file.close()
