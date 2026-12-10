import argparse
import math
import time
from pathlib import Path
from typing import Optional, Sequence

import cv2
import PySimpleGUI as sg
from huggingface_hub import hf_hub_download
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pose_io import (RECORDED_JOINTS, PoseCsvRecorder, create_pose_template_csv,
                     get_csv_path, get_pose_template_csv_path, load_pose_templates)
from pose_processing import calculate_spine_rotations, draw_landmarks_on_image, get_pose_rotations
from pose_view import VideoPreview

MODEL_REPO = 'litert-community/MediaPipe-PoseLandmarker-Heavy'
MODEL_FILENAME = 'pose_landmarker_heavy.task'


def match_pose_template(rotations, spine_rotations, templates):
  """Return the best (pose_id, similarity) using wrapped angle distance."""
  def finite_angle(angle_value):
    if angle_value is None:
      return None
    try:
      angle = float(angle_value)
    except (TypeError, ValueError):
      return None
    return angle if math.isfinite(angle) else None

  current_rotations = {}
  for joint in RECORDED_JOINTS:
    joint_rotations = rotations.get(joint, ())
    for index, axis in enumerate(('yaw', 'pitch', 'roll')):
      value = joint_rotations[index] if len(joint_rotations) > index else None
      current_rotations[f'{joint}_{axis}'] = finite_angle(value)
  for index, axis in enumerate(('yaw', 'pitch', 'roll')):
    value = spine_rotations[index] if len(spine_rotations) > index else None
    current_rotations[f'spine_{axis}'] = finite_angle(value)

  best_match = None
  for template in templates:
    differences = []
    for column, current_angle in current_rotations.items():
      template_angle = finite_angle(template['rotations'].get(column))
      if current_angle is None or template_angle is None:
        continue
      difference = abs((current_angle - template_angle + 180) % 360 - 180)
      differences.append(difference / 180)
    if not differences:
      continue
    similarity = 1 - sum(differences) / len(differences)
    if best_match is None or similarity > best_match[1]:
      best_match = (template['pose_id'], similarity)
  return best_match

DELEGATES = {
    'cpu': python.BaseOptions.Delegate.CPU,
    'gpu': python.BaseOptions.Delegate.GPU,
}


def run(model: str,
        video_source: str,
        delegate: python.BaseOptions.Delegate = python.BaseOptions.Delegate.CPU,
        exercise: Optional[str] = None,
        arm: str = 'right',
        calibration_reps: int = 3,
        target: Optional[float] = None,
        reference: Optional[dict] = None,
        max_repetitions: Optional[int] = None,
        ):
  """Detects the pose landmarks in a video file or webcam.

  Args:
    model: Path of the pose landmarker model bundle.
    video_source: Path of the video file or camera index as string.
    delegate: The hardware to run the model on.
    exercise: 'abduction', 'flexion' or 'extension' to count repetitions and
      give feedback on screen (exercise_session.py); None shows the pose only.
    arm: The exercising arm, 'left' or 'right'.
    calibration_reps: Repetitions done under supervision that become the
      person's reference before the others are judged (0 = Table 3 rules).
    target: Target angle entered by the therapist (degrees); used with the
      Table 3 rules instead of calibration.
    reference: A stored personal reference (from an earlier calibration);
      used with the personal rules, no calibration repetitions.
    max_repetitions: Stop after this many judged repetitions (one set).

  Returns:
    The ExerciseSession when ``exercise`` is given (results of the set), else None.
  """
  if not video_source:
    sg.popup_ok('No video source specified. Please select a video file or use webcam.')
    return

  # STEP 2: Create an PoseLandmarker object.
  base_options = python.BaseOptions(model_asset_path=model, delegate=delegate)
  options = vision.PoseLandmarkerOptions(
      base_options=base_options,
      running_mode=vision.RunningMode.VIDEO,
      output_segmentation_masks=True)
  
  try:
    detector = vision.PoseLandmarker.create_from_options(options)
  except Exception as e:
    if delegate == python.BaseOptions.Delegate.GPU:
      print(f"Error: GPU delegate not supported or failed to initialize. Falling back to CPU. ({e})")
      base_options = python.BaseOptions(model_asset_path=model, delegate=python.BaseOptions.Delegate.CPU)
      options = vision.PoseLandmarkerOptions(
          base_options=base_options,
          running_mode=vision.RunningMode.VIDEO,
          output_segmentation_masks=True)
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
    print(f"Error: Could not open video source {video_source}")
    cap.release()
    detector.close()
    sg.popup_ok(f"Unable to open video source:\n{video_source}\n\n"
                   "Check that the path is valid and accessible, then retry.")
    return

  print("Starting video analysis. Press 'q' to quit.")

  csv_path = get_csv_path(video_source, cap_source)
  try:
    csv_recorder = PoseCsvRecorder(csv_path)
  except PermissionError:
    cap.release()
    detector.close()
    sg.popup_ok(f"Unable to write output file:\n{csv_path}\n\n"
                   "Close the file if it is open, then retry.")
    return

  pose_template_path = get_pose_template_csv_path()
  try:
    create_pose_template_csv(pose_template_path)
  except PermissionError:
    csv_recorder.close()
    cap.release()
    detector.close()
    sg.popup_ok(f"Unable to create pose-label template:\n{pose_template_path}\n\n"
                "Check that the folder is writable, then retry.")
    return
  try:
    pose_templates = load_pose_templates(pose_template_path)
  except (OSError, ValueError) as e:
    csv_recorder.close()
    cap.release()
    detector.close()
    sg.popup_ok(f"Unable to read pose templates:\n{pose_template_path}\n\n{e}")
    return
  pose_template_names = {template['pose_id']: template['name'] for template in pose_templates}

  session = None
  last_result = None
  stop_frame = None
  if exercise:
    from dataclasses import replace
    from exercise_session import ExerciseSession, draw_feedback, save_results
    from scoring import Rules
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and fps > 1 else 30.0
    if reference is not None:
      session = ExerciseSession(exercise, arm, fps, reference=reference)
    elif target is not None:
      session = ExerciseSession(exercise, arm, fps,
                                rules=replace(Rules.for_exercise(exercise), target_peak=target))
    else:
      session = ExerciseSession(exercise, arm, fps, calibration_reps=calibration_reps)

  frame_count = 0
  last_timestamp_ms = -1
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

    # Check quality
    low_visibility = False
    pose_rotations = []
    pose_matches = []
    pose_names = []
    if detection_result.pose_world_landmarks:
      for landmarks_res in detection_result.pose_world_landmarks:
            rotations = get_pose_rotations(landmarks_res)
            pose_rotations.append(rotations)

            # Check torso and arm landmarks, skipping hands to avoid over-sensitivity
            visibility_check_landmarks = [landmarks_res[idx]
                                           for idx in (11, 12, 13, 14, 15, 16, 23, 24)]
            low_vis_count = sum(1 for lm in visibility_check_landmarks if lm.visibility < 0.5)
            pose_low_visibility = low_vis_count >= 2
            low_visibility = low_visibility or pose_low_visibility
            spine_rotations = calculate_spine_rotations(landmarks_res)
            if min(landmarks_res[idx].visibility for idx in (11, 12, 23, 24)) < 0.5:
                spine_rotations = (None, None, None, None)
            if not pose_low_visibility:
                csv_recorder.write(frame_count, timestamp_ms, rotations, spine_rotations)
                pose_match = match_pose_template(rotations, spine_rotations, pose_templates)
            else:
                pose_match = None
            pose_matches.append(pose_match)
            pose_names.append(pose_template_names.get(pose_match[0], '') if pose_match else '')
    else:
        # No pose detected is also a form of low visibility/quality
        low_visibility = True

    # STEP 5: Process the detection result. Visualize it.
    annotated_image = draw_landmarks_on_image(rgb_frame, detection_result, pose_rotations,
                                              low_visibility, pose_matches, pose_names)
    if session is not None:
      if detection_result.pose_landmarks:
        height, width = rgb_frame.shape[:2]
        landmarks = detection_result.pose_landmarks[0]
        image_points = [(lm.x * width, lm.y * height, lm.z * width) for lm in landmarks]
        feedback = session.update(image_points, [lm.visibility for lm in landmarks])
      else:
        feedback = session.update(None)
      if feedback.finished is not None:
        last_result = feedback.finished
      annotated_image = draw_feedback(annotated_image, feedback, session, last_result)
      if (max_repetitions and stop_frame is None and feedback.finished is not None
          and session.summary()['judged'] >= max_repetitions):
        stop_frame = frame_count + int(2 * session.fps)    # keep the last result on screen

    # Create one resizable preview for both video files and camera streams.
    if preview is None:
      preview = VideoPreview(annotated_image.shape[1], annotated_image.shape[0])
    if not preview.show(annotated_image):
      break
    if stop_frame is not None and frame_count >= stop_frame:
      break

  csv_recorder.close()
  if session is not None:
    session.finish()
    data_path = Path(csv_path)
    results_path = data_path.with_name(data_path.stem.removesuffix('_data') + '_repetitions.csv')
    save_results(session, results_path)
    summary = session.summary()
    print(f"Repetitions: {summary['repetitions']} (calibration {summary['calibration']}), "
          f"correct {summary['correct']}/{summary['judged']}, results: {results_path}")
  cap.release()
  if preview is not None:
    preview.close()
  detector.close()
  return session


def select_file() -> tuple[Optional[str], str]:
  """Shows a dialog to select a video file or use webcam and hardware delegate."""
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
      help='Path of the input video file or camera index.',
      default=None)
  parser.add_argument(
      '--delegate',
      help='Hardware to run the model on.',
      choices=sorted(DELEGATES),
      default='cpu')
  parser.add_argument(
      '--headless',
      nargs='+',
      metavar='VIDEO_OR_FOLDER',
      help='Process video files or folders without any window and write '
      '<stem>_data.csv, <stem>_landmarks.csv and <stem>_image_landmarks.csv '
      'for each video.')
  parser.add_argument(
      '--output-dir',
      help='Folder for headless CSV output. Defaults to next to each video.',
      default=None)
  parser.add_argument(
      '--exercise',
      choices=('abduction', 'flexion', 'extension'),
      help='Count repetitions of this exercise and show feedback on screen.',
      default=None)
  parser.add_argument(
      '--arm',
      choices=('left', 'right'),
      help='Exercising arm (with --exercise).',
      default='right')
  parser.add_argument(
      '--calibration-reps',
      type=int,
      help='Supervised repetitions that set the person\'s reference (default 3; '
      '0 = Table 3 thresholds).',
      default=3)
  parser.add_argument(
      '--target',
      type=float,
      help='Target angle set by the therapist, in degrees (Table 3 rules, no calibration).',
      default=None)
  parser.add_argument(
      '--num-poses',
      type=int,
      help='Maximum number of people to detect in headless mode.',
      default=1)
  args = parser.parse_args(argv)

  model_path = args.model or hf_hub_download(
      repo_id=MODEL_REPO, filename=MODEL_FILENAME)

  if getattr(args, 'headless', None):
    from pose_batch import run_batch
    summaries = run_batch(model_path, args.headless, args.output_dir,
                          DELEGATES[args.delegate], args.num_poses)
    if not summaries or any('error' in summary for summary in summaries):
      raise SystemExit(1)
    return
  video_source = args.video
  delegate_str = args.delegate

  if video_source is None:
    video_source, gui_delegate = select_file()
    # Use GUI delegate only if not provided via CLI (CLI default is 'cpu')
    # However, since argparse default is 'cpu', we need to check if it was explicitly passed.
    # To keep it simple, if video_source was not provided (triggering GUI), we use GUI delegate.
    delegate_str = gui_delegate

  if video_source is None:
    print('No video source selected. Exiting.')
    return

  run(model_path, video_source, DELEGATES[delegate_str], args.exercise, args.arm,
      args.calibration_reps, args.target)


if __name__ == '__main__':
  main()
