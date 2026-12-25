import argparse
import copy
import json
import math
import sys
import time
from typing import Optional, Sequence

import cv2
from huggingface_hub import hf_hub_download
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pose_io import (RECORDED_JOINTS, PoseCsvRecorder, create_pose_template_csv,
                     get_csv_path, get_pose_template_csv_path, load_pose_templates)
from pose_processing import calculate_spine_rotations, draw_landmarks_on_image, get_pose_rotations
from pose_session import PoseSession, show_session_summary

MODEL_REPO = 'litert-community/MediaPipe-PoseLandmarker-Heavy'
MODEL_FILENAME = 'pose_landmarker_heavy.task'


def _keep_first_pose(detection_result):
  """Discard all but the first person's outputs from a pose detection."""
  for result_name in ('pose_landmarks', 'pose_world_landmarks', 'segmentation_masks'):
    results = getattr(detection_result, result_name, None)
    if results is not None:
      del results[1:]
  return detection_result


def _reuse_missing_arm_landmarks(detection_result, previous_landmarks):
  """Fill missing arm landmarks with elbow interpolation or the last reliable positions."""
  normalized_poses = getattr(detection_result, 'pose_landmarks', None)
  world_poses = getattr(detection_result, 'pose_world_landmarks', None)

  if not normalized_poses or not world_poses:
    return

  arm_landmark_indices = range(11, 23)
  elbow_neighbors = {13: (11, 15), 14: (12, 16)}

  def reliable(landmark):
    try:
      return (0.5 <= landmark.visibility <= 1.0 and
              all(math.isfinite(value)
                  for value in (landmark.x, landmark.y, landmark.z)))
    except (AttributeError, TypeError, ValueError):
      return False

  def landmark_at(landmarks, index):
    return landmarks[index] if index < len(landmarks) else None

  def reuse_position(current, previous):
    reused = copy.copy(previous)
    try:
      reused.visibility = current.visibility if current is not None else 0.0
    except (AttributeError, TypeError, ValueError):
      pass
    return reused

  def interpolate_position(start, end, current):
    interpolated = copy.copy(current) if current is not None else copy.copy(start)
    interpolated.x = (start.x + end.x) / 2
    interpolated.y = (start.y + end.y) / 2
    interpolated.z = (start.z + end.z) / 2
    try:
      interpolated.visibility = current.visibility if current is not None else 0.0
    except (AttributeError, TypeError, ValueError):
      pass
    return interpolated

  normalized = list(normalized_poses[0])
  world = list(world_poses[0])
  for joint_index in arm_landmark_indices:
    current_normalized = landmark_at(normalized, joint_index)
    current_world = landmark_at(world, joint_index)
    if reliable(current_normalized) and reliable(current_world):
      previous_landmarks[joint_index] = current_normalized, current_world
      continue

    if joint_index in elbow_neighbors:
      shoulder_index, hand_index = elbow_neighbors[joint_index]
      normalized_shoulder = landmark_at(normalized, shoulder_index)
      normalized_hand = landmark_at(normalized, hand_index)
      world_shoulder = landmark_at(world, shoulder_index)
      world_hand = landmark_at(world, hand_index)
      if (reliable(normalized_shoulder) and reliable(normalized_hand) and
          reliable(world_shoulder) and reliable(world_hand)):
        normalized_landmark = interpolate_position(
            normalized_shoulder, normalized_hand, current_normalized)
        world_landmark = interpolate_position(
            world_shoulder, world_hand, current_world)
        while len(normalized) <= joint_index:
          normalized.append(None)
        while len(world) <= joint_index:
          world.append(None)
        normalized[joint_index] = normalized_landmark
        world[joint_index] = world_landmark
        continue

    if joint_index not in previous_landmarks:
      continue

    previous_normalized, previous_world = previous_landmarks[joint_index]
    normalized_landmark = reuse_position(current_normalized, previous_normalized)
    world_landmark = reuse_position(current_world, previous_world)
    while len(normalized) <= joint_index:
      normalized.append(None)
    while len(world) <= joint_index:
      world.append(None)
    normalized[joint_index] = normalized_landmark
    world[joint_index] = world_landmark

  normalized_poses[0] = normalized
  world_poses[0] = world


def match_pose_template(rotations, spine_rotations, templates, *, live=False):
  """Return a live assessment or the original (ID, normalized score) pair."""
  from pose_matching import assess_pose, compare_sparse_templates

  if not live and not any(all(template['rotations'].get(f'{joint}_{axis}') is not None
                              for joint in (*RECORDED_JOINTS, 'spine')
                              for axis in ('yaw', 'pitch', 'roll')) for template in templates):
    return compare_sparse_templates(rotations, spine_rotations, templates)
  result = assess_pose(rotations, spine_rotations, templates)
  if live or result is None:
    return result
  return result.pose_id, result.score / 100


DELEGATES = {
    'cpu': python.BaseOptions.Delegate.CPU,
    'gpu': python.BaseOptions.Delegate.GPU,
}


def _load_ui():
  import PySimpleGUI as sg
  from pose_view import VideoPreview
  return sg, VideoPreview


def run(model: str,
        video_source: str,
        delegate: python.BaseOptions.Delegate = python.BaseOptions.Delegate.CPU,
        *, headless: bool = False
        ) -> Optional[PoseSession]:
  """Detects the pose landmarks in a video file or webcam.

  Args:
    model: Path of the pose landmarker model bundle.
    video_source: Path of the video file or camera index as string.
    delegate: The hardware to run the model on.
    headless: Skip all UI and raise errors instead of opening dialogs.
  """
  if not headless:
    sg, VideoPreview = _load_ui()

  def report_error(message):
    if headless:
      raise RuntimeError(message)
    sg.popup_ok(message)

  if not video_source:
    report_error('No video source specified. Please select a video file or use webcam.')
    return

  # STEP 2: Create an PoseLandmarker object.
  base_options = python.BaseOptions(model_asset_path=model, delegate=delegate)
  options = vision.PoseLandmarkerOptions(
      base_options=base_options,
      running_mode=vision.RunningMode.VIDEO,
      num_poses=1,
      output_segmentation_masks=not headless)
  
  try:
    detector = vision.PoseLandmarker.create_from_options(options)
  except Exception as e:
    if delegate == python.BaseOptions.Delegate.GPU:
      print(f"GPU initialization failed. Falling back to CPU. ({e})", file=sys.stderr)
      base_options = python.BaseOptions(model_asset_path=model, delegate=python.BaseOptions.Delegate.CPU)
      options = vision.PoseLandmarkerOptions(
          base_options=base_options,
          running_mode=vision.RunningMode.VIDEO,
          num_poses=1,
          output_segmentation_masks=not headless)
      detector = vision.PoseLandmarker.create_from_options(options)
    else:
      raise e

  # STEP 3: Load the input video.
  # Try to convert video_source to int for webcam
  try:
    cap_source = int(video_source)
  except ValueError:
    cap_source = video_source

  cap = cv2.VideoCapture(cap_source)
  if not cap.isOpened():
    cap.release()
    detector.close()
    report_error(f"Unable to open video source:\n{video_source}\n\n"
                   "Check that the path is valid and accessible, then retry.")
    return

  if not headless:
    print("Starting video analysis. Press 'q' to quit.")

  csv_path = get_csv_path(video_source, cap_source)
  try:
    csv_recorder = PoseCsvRecorder(csv_path)
  except PermissionError:
    cap.release()
    detector.close()
    report_error(f"Unable to write output file:\n{csv_path}\n\n"
                   "Close the file if it is open, then retry.")
    return

  pose_template_path = get_pose_template_csv_path()
  try:
    create_pose_template_csv(pose_template_path)
  except PermissionError:
    csv_recorder.close()
    cap.release()
    detector.close()
    report_error(f"Unable to create pose-label template:\n{pose_template_path}\n\n"
                "Check that the folder is writable, then retry.")
    return
  try:
    pose_templates = load_pose_templates(pose_template_path)
  except (OSError, ValueError) as e:
    csv_recorder.close()
    cap.release()
    detector.close()
    report_error(f"Unable to read pose templates:\n{pose_template_path}\n\n{e}")
    return
  pose_template_names = {template['pose_id']: template['name'].strip()
                         for template in pose_templates}
  pose_templates_by_id = {template['pose_id']: template for template in pose_templates}
  session = PoseSession(pose_templates)

  frame_count = 0
  last_timestamp_ms = -1
  last_arm_landmarks = {}
  preview = None
  while cap.isOpened():
    success, frame = cap.read()
    if not success:
      break
    
    frame_count += 1

    # Convert the BGR image to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Keep video timestamps in the video's timebase; cameras use a monotonic clock.
    if isinstance(cap_source, int):
        timestamp_ms = time.monotonic_ns() // 1_000_000
    else:
        position_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        timestamp_ms = int(position_ms) if math.isfinite(position_ms) else last_timestamp_ms + 1
    timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
    last_timestamp_ms = timestamp_ms

    # STEP 4: Detect pose landmarks from the input image.
    detection_result = detector.detect_for_video(mp_image, timestamp_ms)
    _keep_first_pose(detection_result)
    _reuse_missing_arm_landmarks(detection_result, last_arm_landmarks)

    # Check quality
    low_visibility = False
    pose_rotations = []
    pose_matches = []
    pose_names = []
    pose_cues = []
    matched_templates = []
    assessment = None
    if detection_result.pose_world_landmarks:
      landmarks_res = detection_result.pose_world_landmarks[0]
      rotations = get_pose_rotations(landmarks_res)
      pose_rotations.append(rotations)

      # Check torso and arm landmarks, skipping hands to avoid over-sensitivity
      visibility_check_landmarks = [landmarks_res[idx]
                                     for idx in (11, 12, 13, 14, 15, 16, 23, 24)]
      low_vis_count = sum(1 for lm in visibility_check_landmarks
                          if not 0.5 <= lm.visibility <= 1.0)
      low_visibility = low_vis_count >= 2
      spine_rotations = calculate_spine_rotations(landmarks_res)
      if min(landmarks_res[idx].visibility for idx in (11, 12, 23, 24)) < 0.5:
        spine_rotations = (None, None, None, None)
      if not low_visibility:
        csv_recorder.write(frame_count, timestamp_ms, rotations, spine_rotations)
      assessment = (match_pose_template(rotations, spine_rotations, pose_templates, live=True)
                    if low_vis_count == 0 else None)
      if not headless:
        if assessment:
          pose_matches.append((assessment.pose_id, assessment.score / 100))
          pose_names.append(pose_template_names[assessment.pose_id])
          pose_cues.append(assessment.cue if pose_names[-1] else '')
          matched_templates.append(pose_templates_by_id[assessment.pose_id])
        else:
          pose_matches.append(None)
          pose_names.append('')
          matched_templates.append(None)
          if low_vis_count:
            pose_cues.append('Keep shoulders, arms and hips in view')
          elif not pose_templates:
            pose_cues.append('No pose templates loaded')
          else:
            pose_cues.append('No clear pose match')
    else:
        # No pose detected is also a form of low visibility/quality
        low_visibility = True

    session.observe(assessment, timestamp_ms)
    if headless:
      continue

    # STEP 5: Process the detection result. Visualize it.
    annotated_image = draw_landmarks_on_image(rgb_frame, detection_result, pose_rotations,
                                              low_visibility, pose_matches, pose_names, pose_cues,
                                              matched_templates)

    # Create one resizable preview for both video files and camera streams.
    if preview is None:
      preview = VideoPreview(annotated_image.shape[1], annotated_image.shape[0])
    if not preview.show(annotated_image):
      break

  csv_recorder.close()
  cap.release()
  if preview is not None:
    preview.close()
  detector.close()
  if headless:
    if not frame_count:
      raise RuntimeError(f"No frames decoded from {video_source}")
    session.results()
  else:
    show_session_summary(session, sg)
  return session


def select_file() -> tuple[Optional[str], str]:
  """Shows a dialog to select a video file or use webcam and hardware delegate."""
  sg, _ = _load_ui()
  layout = [
      [sg.Text('Select a video file or use webcam for analysis')],
      [sg.Input(key='-FILE-'), sg.FileBrowse(file_types=(("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")))],
      [sg.Text('Hardware:')],
      [sg.Radio('CPU', "DELEGATE", default=True, key='-CPU-'), 
       sg.Radio('GPU', "DELEGATE", key='-GPU-')],
      [sg.Button('Use Video', key='-VIDEO-'), sg.Button('Use Webcam', key='-CAM-'), sg.Button('Close')]
  ]

  window = sg.Window('Pose Landmarker Setup', layout)
  event, values = window.read()
  window.close()

  delegate = 'gpu' if values.get('-GPU-') else 'cpu'

  if event == '-VIDEO-':
    return values['-FILE-'], delegate
  if event == '-CAM-':
    return '0', delegate  # Camera index 0
  return None, delegate


def main(argv: Optional[Sequence[str]] = None) -> None:
  parser = argparse.ArgumentParser(
      description=__doc__,
      formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument(
      '--model',
      help='Path of the pose landmarker model. Downloaded from Hugging Face if '
      'omitted.',
      default=None)
  parser.add_argument(
      '--video',
      help='Video path or camera index. Runs headlessly by default and prints JSON.',
      default=None)
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument('--headless', action='store_true', help='Require --video and skip all windows.')
  mode.add_argument('--preview', action='store_true', help='Show preview and results for --video.')
  parser.add_argument(
      '--delegate',
      help='Hardware to run the model on.',
      choices=sorted(DELEGATES),
      default='cpu')
  args = parser.parse_args(argv)

  video_source = args.video
  delegate_str = args.delegate
  headless = video_source is not None and not args.preview

  if video_source is None:
    if args.headless:
      parser.error('--headless requires --video')
    video_source, delegate_str = select_file()

  if video_source is None:
    print('No video source selected. Exiting.')
    return

  model_path = args.model or hf_hub_download(
      repo_id=MODEL_REPO, filename=MODEL_FILENAME)
  try:
    session = run(model_path, video_source, DELEGATES[delegate_str], headless=headless)
  except (RuntimeError, OSError, ValueError) as error:
    if headless:
      parser.exit(1, f'{error}\n')
    raise
  if headless:
    rows, general = session.results()
    print(json.dumps({
        'general_score': general,
        'exercises': [
            {'pose_id': pose_id, 'name': name, 'count': count, 'average_score': average,
             'repetitions': [
                 {'score': score, 'reach_ms': timing.reach_ms, 'return_ms': timing.return_ms}
                 for score, timing in zip(session.scores[pose_id], session.timings[pose_id])]}
            for name, pose_id, count, average in rows]}))


if __name__ == '__main__':
  main()
