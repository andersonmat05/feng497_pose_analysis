"""REHAB24-6 adapter: OptiTrack mocap skeletons and MediaPipe video output.

Source: https://zenodo.org/records/13305826 (Černek, Sedmidubsky, Budikova,
SISAP 2024), licence CC BY-NC 4.0. Ex1 is arm abduction ("sideway raising of
the straightened right arm"). Needed files: ``3d_joints.zip``,
``joints_names.txt``, ``Segmentation.csv`` and ``videos.zip``.

Checked on the real files (2026-12-10):
* ``3d_joints/ExN/<video>-30fps.npy`` has shape (frames, 26, 4): x, y, z in
  metres plus a homogeneous 1; y is up. It has exactly as many frames as the
  30 fps videos, and ``Segmentation.csv`` is indexed in those 30 fps frames.
* Joint names follow the BVH convention: ``LeftShoulder`` is the clavicle,
  ``LeftArm`` the shoulder joint, ``LeftForeArm`` the elbow, ``LeftHand`` the
  wrist. Left/right are the subject's own sides.
* ``Camera17`` is landscape, ``Camera18-...-transposed`` is portrait and
  already upright. ``cam17_orientation`` front/half-profile/profile implies
  side/half-profile/front for camera 18.
"""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from datasets.common import INDEX, NUM_LANDMARKS, Skeleton, center_on_hips, empty_frames

FPS = 30.0

MOCAP_JOINTS = (
    'Hips', 'Spine', 'Spine1', 'Neck', 'Head', 'Head_end',
    'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand', 'LeftHand_end',
    'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand', 'RightHand_end',
    'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'LeftToeBase_end',
    'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase', 'RightToeBase_end')

MOCAP_TO_MEDIAPIPE = {
    'Head': 'nose',
    'LeftArm': 'left_shoulder', 'RightArm': 'right_shoulder',
    'LeftForeArm': 'left_elbow', 'RightForeArm': 'right_elbow',
    'LeftHand': 'left_wrist', 'RightHand': 'right_wrist',
    'LeftUpLeg': 'left_hip', 'RightUpLeg': 'right_hip',
    'LeftLeg': 'left_knee', 'RightLeg': 'right_knee',
    'LeftFoot': 'left_ankle', 'RightFoot': 'right_ankle',
    'LeftToeBase': 'left_foot_index', 'RightToeBase': 'right_foot_index',
}

# Mocap world: y up (right-handed). MediaPipe world: y down, z away from the
# camera. A 180° turn about x (no mirroring); arm and trunk angles do not
# depend on the heading.
MOCAP_TO_MEDIAPIPE_AXES = np.diag([1.0, -1.0, -1.0])

CAMERA18_VIEW = {'front': 'side', 'half-profile': 'half-profile', 'profile': 'front',
                 'side': 'front'}
EXERCISES = {1: 'arm_abduction', 2: 'arm_vw', 3: 'push_ups', 4: 'leg_abduction',
             5: 'leg_lunge', 6: 'squats'}


@dataclass(frozen=True)
class Repetition:
  video_id: str
  number: int
  exercise: int
  person: int
  first_frame: int
  last_frame: int
  cam17_view: str
  correct: bool
  arm: str
  mocap_erroneous: bool
  lights_on: bool
  extra_person: dict          # camera name → 0..3

  def view(self, camera):
    return self.cam17_view if camera == 'Camera17' else CAMERA18_VIEW[self.cam17_view]

  def frames(self):
    """Frame indices (0-based, inclusive range) of this repetition."""
    return slice(self.first_frame, self.last_frame + 1)


def read_segmentation(path, exercise=None):
  repetitions = []
  with open(path, newline='') as file:
    for row in csv.DictReader(file, delimiter=';'):
      if exercise is not None and int(row['exercise_id']) != exercise:
        continue
      subtype = row['exercise_subtype'].strip().lower()
      repetitions.append(Repetition(
          video_id=row['video_id'], number=int(row['repetition_number']),
          exercise=int(row['exercise_id']), person=int(row['person_id']),
          first_frame=int(row['first_frame']), last_frame=int(row['last_frame']),
          cam17_view=row['cam17_orientation'].strip(), correct=row['correctness'] == '1',
          arm='left' if subtype.startswith('left') else 'right',
          mocap_erroneous=row['mocap_erroneous'] == '1', lights_on=row['lights_on'] == '1',
          extra_person={'Camera17': int(row['extra_person_in_cam17']),
                        'Camera18': int(row['extra_person_in_cam18'])}))
  return repetitions


def mocap_path(root, exercise, video_id):
  return Path(root) / '3d_joints' / f'Ex{exercise}' / f'{video_id}-30fps.npy'


def video_path(root, exercise, video_id, camera):
  name = (f'{video_id}-Camera17-30fps.mp4' if camera == 'Camera17'
          else f'{video_id}-Camera18-30fps-transposed.mp4')
  return Path(root) / 'videos' / f'Ex{exercise}' / name


def load_mocap(path, axes=MOCAP_TO_MEDIAPIPE_AXES, meta=None):
  """Load a 30 fps mocap array (frames, 26, 4) into the common Skeleton format."""
  data = np.load(path, allow_pickle=False)
  if data.ndim != 3 or data.shape[1:] != (len(MOCAP_JOINTS), 4):
    raise ValueError(f'{path}: expected (frames, 26, 4), got {data.shape}')
  positions = data[:, :, :3] @ np.asarray(axes).T
  points, visibility = empty_frames(len(positions))
  for mocap_name, mediapipe_name in MOCAP_TO_MEDIAPIPE.items():
    points[:, INDEX[mediapipe_name]] = positions[:, MOCAP_JOINTS.index(mocap_name)]
    visibility[:, INDEX[mediapipe_name]] = 1.0
  return Skeleton(center_on_hips(points), visibility, FPS,
                  dict(meta or {}, source=str(path)))


def read_landmark_poses(path, total_frames):
  """Read a batch landmark CSV into per-frame pose lists, indexed from frame 0.

  Returns a list of length ``total_frames``; each item is a list of
  (points (33, 3), visibility (33,)) for the poses detected in that frame.
  """
  poses = [[] for _ in range(total_frames)]
  with open(path, newline='') as file:
    reader = csv.reader(file)
    header = next(reader)
    first = header.index('frame')
    start = 4                           # frame, timestamp, pose_index, low_visibility
    for row in reader:
      index = int(row[first]) - 1      # batch frames count from 1
      if not 0 <= index < total_frames:
        continue
      values = np.array([float(v) if v != '' else np.nan for v in row[start:]])
      values = values.reshape(NUM_LANDMARKS, 4)
      poses[index].append((values[:, :3], values[:, 3]))
  return poses


def _bbox_height(points):
  ys = points[:, 1]
  ys = ys[np.isfinite(ys)]
  return float(ys.max() - ys.min()) if len(ys) else 0.0


def select_subject(world_poses, image_poses):
  """Pick one person per frame: the tallest in the image (the nearest person).

  Uses image landmarks only, never the mocap, so the choice is one a live
  system could make. Returns world and image Skeleton-ready arrays with NaN
  where nobody was detected.
  """
  frames = len(world_poses)
  world_points, world_vis = empty_frames(frames)
  image_points, image_vis = empty_frames(frames)
  for frame, (world, image) in enumerate(zip(world_poses, image_poses)):
    if not world or not image:
      continue
    best = max(range(min(len(world), len(image))), key=lambda i: _bbox_height(image[i][0]))
    world_points[frame], world_vis[frame] = world[best]
    image_points[frame], image_vis[frame] = image[best]
  return (world_points, world_vis), (image_points, image_vis)


def load_mediapipe(world_csv, image_csv, total_frames, meta=None):
  """Return (world Skeleton, image Skeleton) aligned to video frames from 0.

  World points are metres in MediaPipe world axes. Image points are pixels
  with x right and y down; their z is MediaPipe's rough relative depth.
  """
  world, image = select_subject(read_landmark_poses(world_csv, total_frames),
                                read_landmark_poses(image_csv, total_frames))
  meta = dict(meta or {})
  return (Skeleton(world[0], world[1], FPS, dict(meta, space='world')),
          Skeleton(image[0], image[1], FPS, dict(meta, space='image')))
