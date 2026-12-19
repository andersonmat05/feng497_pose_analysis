"""Headless batch processing: run pose analysis on video files without any GUI.

For every input video three CSV files are written:
  <stem>_data.csv             joint rotations (same format as the GUI mode)
  <stem>_landmarks.csv        raw MediaPipe world landmarks (metres) for every detected pose
  <stem>_image_landmarks.csv  the same poses' image landmarks in pixels (for 2D angles)
"""
import math
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from pose_io import (LandmarkCsvRecorder, PoseCsvRecorder, get_image_landmark_csv_path,
                     get_landmark_csv_path)
from pose_processing import calculate_spine_rotations, get_pose_rotations

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv')
VISIBILITY_CHECK_LANDMARKS = (11, 12, 13, 14, 15, 16, 23, 24)
SPINE_LANDMARKS = (11, 12, 23, 24)


def collect_videos(inputs):
  """Expand files and folders into a sorted, de-duplicated list of video paths."""
  videos = []
  for item in inputs:
    path = Path(item)
    if path.is_dir():
      videos.extend(sorted(p for p in path.iterdir()
                           if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS))
    elif path.is_file():
      videos.append(path)
    else:
      raise FileNotFoundError(f'Video source not found: {item}')
  unique = []
  for video in videos:
    if video not in unique:
      unique.append(video)
  return unique


def is_low_visibility(world_landmarks):
  """Same rule as the GUI: two or more torso/arm landmarks below 0.5 visibility."""
  return sum(1 for idx in VISIBILITY_CHECK_LANDMARKS
             if world_landmarks[idx].visibility < 0.5) >= 2


def create_detector(model, delegate, num_poses=1):
  def build(selected_delegate):
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model, delegate=selected_delegate),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=num_poses)
    return vision.PoseLandmarker.create_from_options(options)
  try:
    return build(delegate)
  except Exception as e:
    if delegate != python.BaseOptions.Delegate.GPU:
      raise
    print(f'GPU delegate failed ({e}); falling back to CPU.')
    return build(python.BaseOptions.Delegate.CPU)


def process_frames(frames, detector, rotation_recorder, landmark_recorder,
                   image_recorder=None):
  """Run detection over (frame_count, timestamp_ms, rgb_frame) items and record results.

  Returns a summary dict with frame and detection counts.
  """
  summary = {'frames': 0, 'frames_with_pose': 0, 'rotation_rows': 0}
  for frame_count, timestamp_ms, rgb_frame in frames:
    summary['frames'] += 1
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect_for_video(mp_image, timestamp_ms)
    if result.pose_world_landmarks:
      summary['frames_with_pose'] += 1
    image_poses = getattr(result, 'pose_landmarks', None) or ()
    for pose_index, world in enumerate(result.pose_world_landmarks or ()):
      low_visibility = is_low_visibility(world)
      landmark_recorder.write(frame_count, timestamp_ms, pose_index, world, low_visibility)
      if image_recorder is not None and pose_index < len(image_poses):
        image_recorder.write(frame_count, timestamp_ms, pose_index, image_poses[pose_index],
                             low_visibility)
      if low_visibility:
        continue
      rotations = get_pose_rotations(world)
      spine_rotations = calculate_spine_rotations(world)
      if min(world[idx].visibility for idx in SPINE_LANDMARKS) < 0.5:
        spine_rotations = (None, None, None, None)
      rotation_recorder.write(frame_count, timestamp_ms, rotations, spine_rotations)
      summary['rotation_rows'] += 1
  return summary


def read_video_frames(cap):
  """Yield (frame_count, timestamp_ms, rgb_frame) with strictly increasing timestamps."""
  frame_count = 0
  last_timestamp_ms = -1
  while True:
    success, frame = cap.read()
    if not success:
      return
    frame_count += 1
    position_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    timestamp_ms = int(position_ms) if math.isfinite(position_ms) else last_timestamp_ms + 1
    timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
    last_timestamp_ms = timestamp_ms
    yield frame_count, timestamp_ms, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def process_video(model, video_path, output_dir=None, delegate=python.BaseOptions.Delegate.CPU,
                  num_poses=1):
  video_path = Path(video_path)
  folder = Path(output_dir) if output_dir else video_path.parent
  folder.mkdir(parents=True, exist_ok=True)
  rotation_path = folder / f'{video_path.stem}_data.csv'
  landmark_path = get_landmark_csv_path(video_path, folder)
  image_landmark_path = get_image_landmark_csv_path(video_path, folder)

  cap = cv2.VideoCapture(str(video_path))
  if not cap.isOpened():
    cap.release()
    raise OSError(f'Could not open video: {video_path}')
  width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
  height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
  # A fresh detector per video: VIDEO mode needs timestamps to restart from zero.
  detector = create_detector(model, delegate, num_poses)
  rotation_recorder = PoseCsvRecorder(rotation_path)
  landmark_recorder = LandmarkCsvRecorder(landmark_path)
  image_recorder = LandmarkCsvRecorder(image_landmark_path, scale=(width, height, width))
  try:
    summary = process_frames(read_video_frames(cap), detector,
                             rotation_recorder, landmark_recorder, image_recorder)
  finally:
    image_recorder.close()
    landmark_recorder.close()
    rotation_recorder.close()
    detector.close()
    cap.release()
  summary.update(video=str(video_path), rotation_csv=str(rotation_path),
                 landmark_csv=str(landmark_path), image_landmark_csv=str(image_landmark_path))
  return summary


def run_batch(model, inputs, output_dir=None, delegate=python.BaseOptions.Delegate.CPU,
              num_poses=1):
  """Process every video; one failing video does not stop the rest."""
  videos = collect_videos(inputs)
  if not videos:
    print('No videos found.')
    return []
  summaries = []
  for number, video in enumerate(videos, start=1):
    print(f'[{number}/{len(videos)}] {video}')
    try:
      summary = process_video(model, video, output_dir, delegate, num_poses)
    except Exception as e:
      print(f'  FAILED: {e}')
      summaries.append({'video': str(video), 'error': str(e)})
      continue
    print(f"  {summary['frames']} frames, pose in {summary['frames_with_pose']}, "
          f"{summary['rotation_rows']} rotation rows -> {summary['landmark_csv']}")
    summaries.append(summary)
  return summaries
