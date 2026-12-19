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
from pose_session import PoseSession, show_session_summary
from pose_view import VideoPreview

MODEL_REPO = 'litert-community/MediaPipe-PoseLandmarker-Heavy'
MODEL_FILENAME = 'pose_landmarker_heavy.task'

always_write = True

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
  pose_template_names = {template['pose_id']: template['name'].strip()
                         for template in pose_templates}
  pose_templates_by_id = {template['pose_id']: template for template in pose_templates}
  session = PoseSession(pose_templates)

  exercise_session = None
  last_result = None
  stop_frame = None
  if exercise:
    from dataclasses import replace
    from exercise_session import ExerciseSession, draw_feedback, save_results
    from scoring import Rules
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and fps > 1 else 30.0
    if reference is not None:
      exercise_session = ExerciseSession(exercise, arm, fps, reference=reference)
    elif target is not None:
      exercise_session = ExerciseSession(exercise, arm, fps,
                                rules=replace(Rules.for_exercise(exercise), target_peak=target))
    else:
      exercise_session = ExerciseSession(exercise, arm, fps, calibration_reps=calibration_reps)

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
    pose_cues = []
    matched_templates = []
    assessments = []
    if detection_result.pose_world_landmarks:
      for landmarks_res in detection_result.pose_world_landmarks:
            rotations = get_pose_rotations(landmarks_res)
            pose_rotations.append(rotations)

            # Check torso and arm landmarks, skipping hands to avoid over-sensitivity
            visibility_check_landmarks = [landmarks_res[idx]
                                           for idx in (11, 12, 13, 14, 15, 16, 23, 24)]
            low_vis_count = sum(1 for lm in visibility_check_landmarks if not 0.5 <= lm.visibility <= 1.0)
            pose_low_visibility = low_vis_count >= 2
            low_visibility = low_visibility or pose_low_visibility
            spine_rotations = calculate_spine_rotations(landmarks_res)
            if min(landmarks_res[idx].visibility for idx in (11, 12, 23, 24)) < 0.5:
                spine_rotations = (None, None, None, None)
            if not pose_low_visibility or always_write:
                csv_recorder.write(frame_count, timestamp_ms, rotations, spine_rotations)
            assessment = (match_pose_template(rotations, spine_rotations, pose_templates, live=True)
                          if low_vis_count == 0 else None)
            assessments.append(assessment)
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

    # MediaPipe is configured for one person. Do not mix multiple people's
    # poses into a single sequence if a detector returns more than one.
    session.observe(assessments[0] if len(assessments) == 1 else None)

    # STEP 5: Process the detection result. Visualize it.
    annotated_image = draw_landmarks_on_image(rgb_frame, detection_result, pose_rotations,
                                              low_visibility, pose_matches, pose_names, pose_cues,
                                              matched_templates)
    if exercise_session is not None:
      if detection_result.pose_landmarks:
        height, width = rgb_frame.shape[:2]
        landmarks = detection_result.pose_landmarks[0]
        image_points = [(lm.x * width, lm.y * height, lm.z * width) for lm in landmarks]
        feedback = exercise_session.update(image_points, [lm.visibility for lm in landmarks])
      else:
        feedback = exercise_session.update(None)
      if feedback.finished is not None:
        last_result = feedback.finished
      annotated_image = draw_feedback(annotated_image, feedback, exercise_session, last_result)
      if (max_repetitions and stop_frame is None and feedback.finished is not None
          and exercise_session.summary()['judged'] >= max_repetitions):
        stop_frame = frame_count + int(2 * exercise_session.fps)    # keep the last result on screen

    # Create one resizable preview for both video files and camera streams.
    if preview is None:
      preview = VideoPreview(annotated_image.shape[1], annotated_image.shape[0])
    if not preview.show(annotated_image):
      break
    if stop_frame is not None and frame_count >= stop_frame:
      break

  csv_recorder.close()
  if exercise_session is not None:
    exercise_session.finish()
    data_path = Path(csv_path)
    results_path = data_path.with_name(data_path.stem.removesuffix('_data') + '_repetitions.csv')
    save_results(exercise_session, results_path)
    summary = exercise_session.summary()
    print(f"Repetitions: {summary['repetitions']} (calibration {summary['calibration']}), "
          f"correct {summary['correct']}/{summary['judged']}, results: {results_path}")
  cap.release()
  if preview is not None:
    preview.close()
  detector.close()
  if exercise_session is None:
    show_session_summary(session, sg)
  return exercise_session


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
