import argparse
import csv
from typing import Optional, Sequence

import cv2
import PySimpleGUI as sg
from huggingface_hub import hf_hub_download
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_REPO = 'litert-community/MediaPipe-PoseLandmarker-Heavy'
MODEL_FILENAME = 'pose_landmarker_heavy.task'

DELEGATES = {
    'cpu': python.BaseOptions.Delegate.CPU,
    'gpu': python.BaseOptions.Delegate.GPU,
}


def calculate_rotations(origin, target, ref_basis, aux_target=None):
  """Calculates yaw, pitch, and roll of a bone vector (origin -> target)
  relative to a reference basis (x_ref, y_ref, z_ref).
  This uses a formal rotation matrix approach for better accuracy.
  
  aux_target: Optional landmark to refine the local X/Z (roll) orientation.
  
  Returns:
    yaw, pitch, roll, (x_local, y_local, z_local)
  """
  x_ref, y_ref, z_ref = ref_basis
  
  # Bone vector
  v_bone = np.array([target.x - origin.x, 
                     target.y - origin.y, 
                     target.z - origin.z])
  v_bone_norm = np.linalg.norm(v_bone)
  if v_bone_norm < 1e-6:
      return 0, 0, 0, (x_ref, y_ref, z_ref)
  
  # Y_local points along the bone (primary axis)
  y_local = v_bone / v_bone_norm
  
  # Use aux_target to define the Z_local (up/out direction)
  if aux_target:
      v_aux = np.array([aux_target.x - origin.x,
                        aux_target.y - origin.y,
                        aux_target.z - origin.z])
      v_aux_norm = np.linalg.norm(v_aux)
      if v_aux_norm > 1e-6:
          v_aux_unit = v_aux / v_aux_norm
          # X = Y cross Aux
          x_local = np.cross(y_local, v_aux_unit)
          x_norm = np.linalg.norm(x_local)
          if x_norm > 1e-6:
              x_local /= x_norm
              z_local = np.cross(x_local, y_local)
          else:
              # Fallback if collinear
              x_local = np.cross(y_local, z_ref)
              x_norm = np.linalg.norm(x_local)
              if x_norm < 1e-6:
                  x_local = np.cross(x_ref, y_local)
                  x_local /= np.linalg.norm(x_local)
              else:
                  x_local /= x_norm
              z_local = np.cross(x_local, y_local)
      else:
          x_local = np.cross(y_local, z_ref)
          x_local /= np.linalg.norm(x_local)
          z_local = np.cross(x_local, y_local)
  else:
      # If no aux, use parent's Z as reference for X
      x_local = np.cross(y_local, z_ref)
      x_norm = np.linalg.norm(x_local)
      if x_norm < 1e-6:
          x_local = np.cross(x_ref, y_local)
          x_local /= np.linalg.norm(x_local)
      else:
          x_local /= x_norm
      z_local = np.cross(x_local, y_local)

  # R_local = [x_local, y_local, z_local]
  # R_ref = [x_ref, y_ref, z_ref]
  R_ref = np.stack([x_ref, y_ref, z_ref], axis=1)
  R_local = np.stack([x_local, y_local, z_local], axis=1)
  
  # Relative rotation matrix: R_rel = R_ref^T * R_local
  # This expresses R_local in the coordinate system of R_ref
  R_rel = R_ref.T @ R_local
  
  # Extract Euler angles (Yaw, Pitch, Roll) from the rotation matrix.
  # Assuming order Y-Z-X (Roll, Yaw, Pitch) for a bone where Y is the axis.
  # Yaw: rotation around local Z
  # Pitch: rotation around local X
  # Roll: rotation around local Y
  
  # Using standard decomposition for YXZ or similar.
  # Here we'll use a robust method:
  # pitch = asin(R[2,1])
  # yaw = atan2(-R[0,1], R[1,1])
  # roll = atan2(-R[2,0], R[2,2])
  
  pitch = np.degrees(np.arcsin(np.clip(R_rel[2, 1], -1.0, 1.0)))
  yaw = np.degrees(np.arctan2(-R_rel[0, 1], R_rel[1, 1]))
  roll = np.degrees(np.arctan2(-R_rel[2, 0], R_rel[2, 2]))
  
  return yaw, pitch, roll, (x_local, y_local, z_local)


def draw_axis(img, origin_2d, basis, length=50):
  """Draws a 3D coordinate system (basis) starting from origin_2d on the image.
  basis: (x_axis, y_axis, z_axis) as 3D vectors.
  """
  x_axis, y_axis, z_axis = basis
  
  # For drawing, we only use the X and Y components of the basis vectors
  # as they relate to the image plane. Since MediaPipe world coordinates
  # are metric (meters), we treat them as directions.
  
  def project(vector):
      # Simple projection: ignore Z for screen space direction, 
      # but invert Y because image Y increases downwards.
      return (int(origin_2d[0] + vector[0] * length), 
              int(origin_2d[1] + vector[1] * length))

  # X-axis (Red)
  cv2.line(img, origin_2d, project(x_axis), (255, 0, 0), 2)
  # Y-axis (Green)
  cv2.line(img, origin_2d, project(y_axis), (0, 255, 0), 2)
  # Z-axis (Blue)
  cv2.line(img, origin_2d, project(z_axis), (0, 0, 255), 2)


def get_pose_rotations(pose_world_landmarks):
    """Calculates all joint rotations for the shoulder and arm skeleton.
    Returns:
        dict: Rotations for L/R Shoulder and Elbows, and the basis vectors.
    """
    # 1. Define global-to-shoulder (torso) reference basis
    # Use shoulders (11, 12) and hips (23, 24) for a stable torso basis
    right_shoulder_w = pose_world_landmarks[12]
    left_shoulder_w = pose_world_landmarks[11]
    right_hip_w = pose_world_landmarks[24]
    left_hip_w = pose_world_landmarks[23]

    # Torso Y-axis: Upward vector from mid-hip to mid-shoulder
    mid_hip = np.array([(right_hip_w.x + left_hip_w.x) / 2,
                        (right_hip_w.y + left_hip_w.y) / 2,
                        (right_hip_w.z + left_hip_w.z) / 2])
    mid_shoulder = np.array([(right_shoulder_w.x + left_shoulder_w.x) / 2,
                             (right_shoulder_w.y + left_shoulder_w.y) / 2,
                             (right_shoulder_w.z + left_shoulder_w.z) / 2])
    v_torso_y = mid_shoulder - mid_hip
    v_torso_y_norm = np.linalg.norm(v_torso_y)
    if v_torso_y_norm > 1e-6:
        v_torso_y /= v_torso_y_norm
    else:
        v_torso_y = np.array([0, -1, 0]) # MediaPipe Y is down

    # Torso X-axis: Vector from right shoulder to left shoulder, orthogonalized to Y
    v_sh_line = np.array([left_shoulder_w.x - right_shoulder_w.x,
                          left_shoulder_w.y - right_shoulder_w.y,
                          left_shoulder_w.z - right_shoulder_w.z])
    v_torso_z = np.cross(v_sh_line, v_torso_y)
    v_torso_z_norm = np.linalg.norm(v_torso_z)
    if v_torso_z_norm > 1e-6:
        v_torso_z /= v_torso_z_norm
    else:
        v_torso_z = np.array([0, 0, 1])

    v_torso_x = np.cross(v_torso_y, v_torso_z)

    # Reference basis for Left side (X points Left relative to torso)
    basis_l_ref = (v_torso_x, v_torso_y, v_torso_z)
    # Reference basis for Right side (X points Right relative to torso)
    basis_r_ref = (-v_torso_x, v_torso_y, -v_torso_z)

    # Bone processing
    # Left Upper Arm
    yaw_l_sh, pitch_l_sh, roll_l_sh, basis_l_u_arm = calculate_rotations(
        pose_world_landmarks[11], pose_world_landmarks[13], basis_l_ref)
    
    # Left Lower Arm (relative to Left Upper Arm basis)
    yaw_l_el, pitch_l_el, roll_l_el, basis_l_l_arm = calculate_rotations(
        pose_world_landmarks[13], pose_world_landmarks[15], basis_l_u_arm, 
        aux_target=pose_world_landmarks[19])
    
    # Right Upper Arm
    yaw_r_sh, pitch_r_sh, roll_r_sh, basis_r_u_arm = calculate_rotations(
        pose_world_landmarks[12], pose_world_landmarks[14], basis_r_ref)
    
    # Right Lower Arm (relative to Right Upper Arm basis)
    yaw_r_el, pitch_r_el, roll_r_el, basis_r_l_arm = calculate_rotations(
        pose_world_landmarks[14], pose_world_landmarks[16], basis_r_u_arm,
        aux_target=pose_world_landmarks[20])

    return {
        'l_sh': (yaw_l_sh, pitch_l_sh, roll_l_sh, basis_l_u_arm),
        'l_el': (yaw_l_el, pitch_l_el, roll_l_el, basis_l_l_arm),
        'r_sh': (yaw_r_sh, pitch_r_sh, roll_r_sh, basis_r_u_arm),
        'r_el': (yaw_r_el, pitch_r_el, roll_r_el, basis_r_l_arm)
    }


def draw_landmarks_on_image(rgb_image, detection_result, low_visibility=False):
  pose_landmarks_list = detection_result.pose_landmarks
  pose_world_landmarks_list = detection_result.pose_world_landmarks
  annotated_image = np.copy(rgb_image)
  height, width, _ = annotated_image.shape

  if low_visibility:
    text = "Low Visibility"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    thickness = 2
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (width - text_size[0]) // 2
    text_y = 50
    cv2.putText(annotated_image, text, (text_x, text_y), font, font_scale, (255, 0, 0), thickness, cv2.LINE_AA)

  # Define specific landmarks and connections for shoulders, arms, and hands
  # 11: L shoulder, 12: R shoulder, 13: L elbow, 14: R elbow, 15: L wrist, 16: R wrist
  # 17: L pinky, 19: L index, 18: R pinky, 20: R index
  landmarks = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
  connections = [
      (11, 12),  # Shoulders
      (11, 13), (13, 15),  # Left arm
      (12, 14), (14, 16),  # Right arm
      (15, 17), (15, 19),  # Left hand
      (16, 18), (16, 20)   # Right hand
  ]

  for i in range(len(pose_landmarks_list)):
    pose_landmarks = pose_landmarks_list[i]
    pose_world_landmarks = pose_world_landmarks_list[i]

    height, width, _ = annotated_image.shape

    # Draw specific landmarks
    for idx in landmarks:
      landmark = pose_landmarks[idx]
      x_pixel = int(landmark.x * width)
      y_pixel = int(landmark.y * height)
      cv2.circle(annotated_image, (x_pixel, y_pixel), 3, (255, 255, 0), -1)

    # Draw specific connections
    for start_idx, end_idx in connections:
      start_lm = pose_landmarks[start_idx]
      end_lm = pose_landmarks[end_idx]
      start_point = (int(start_lm.x * width), int(start_lm.y * height))
      end_point = (int(end_lm.x * width), int(end_lm.y * height))
      cv2.line(annotated_image, start_point, end_point, (255, 255, 0), 2)

    # Calculate and draw yaw/pitch at joints
    rotations = get_pose_rotations(pose_world_landmarks)

    results = [
        (11, 13, "L SHOULDER", *rotations['l_sh']),
        (13, 15, "L ELBOW", *rotations['l_el']),
        (12, 14, "R SHOULDER", *rotations['r_sh']),
        (14, 16, "R ELBOW", *rotations['r_el'])
    ]

    for start_idx, end_idx, label, yaw, pitch, roll, basis in results:
      lm_start = pose_landmarks[start_idx]
      lm_end = pose_landmarks[end_idx]
      
      # Bone confidence as average visibility of both landmarks
      confidence = (lm_start.visibility + lm_end.visibility) / 2.0
      
      x_pixel = int(lm_start.x * width)
      y_pixel = int(lm_start.y * height)

      # Draw local coordinate system
      draw_axis(annotated_image, (x_pixel, y_pixel), basis)

      cv2.putText(
          annotated_image,
          f"{label} ({confidence:.2f})\nY:{yaw:.1f} P:{pitch:.1f} R:{roll:.1f}",
          (x_pixel + 10, y_pixel - 10),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.5,
          (255, 255, 255),
          1,
          cv2.LINE_AA
      )

  return annotated_image


def run(model: str,
        video_source: str,
        delegate: python.BaseOptions.Delegate = python.BaseOptions.Delegate.CPU
        ) -> None:
  """Detects the pose landmarks in a video file or webcam.

  Args:
    model: Path of the pose landmarker model bundle.
    video_source: Path of the video file or camera index as string.
    delegate: The hardware to run the model on.
  """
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
    detector.close()
    return

  print("Starting video analysis. Press 'q' to quit.")

  csv_file = open('pose_data.csv', mode='w', newline='')
  csv_writer = csv.writer(csv_file)
  
  # Create CSV header: frame, timestamp, then x, y, z, visibility for specific landmarks (11-20)
  # Also include rotations for shoulders and elbows
  header = ['frame', 'timestamp']
  recorded_landmarks = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
  for i in recorded_landmarks:
      header.extend([f'x{i}', f'y{i}', f'z{i}', f'v{i}'])
  
  for joint in ['l_sh', 'l_el', 'r_sh', 'r_el']:
      header.extend([f'{joint}_yaw', f'{joint}_pitch', f'{joint}_roll'])
  
  csv_writer.writerow(header)

  frame_count = 0
  while cap.isOpened():
    success, frame = cap.read()
    if not success:
      break
    
    frame_count += 1

    # Convert the BGR image to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Get timestamp in milliseconds
    timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))

    # For webcam, CAP_PROP_POS_MSEC might be 0, so we can use a counter or time.time()
    if cap_source == 0 or timestamp_ms == 0:
        import time
        timestamp_ms = int(time.time() * 1000)

    # STEP 4: Detect pose landmarks from the input image.
    detection_result = detector.detect_for_video(mp_image, timestamp_ms)

    # Check quality
    low_visibility = False
    if detection_result.pose_landmarks:
        for landmarks_res in detection_result.pose_landmarks:
            # Only account for arm and shoulder bones (11, 12, 13, 14, 15, 16)
            # We skip hand landmarks for visibility check to avoid over-sensitivity
            visibility_check_landmarks = [landmarks_res[idx] for idx in [11, 12, 13, 14, 15, 16]]
            low_vis_count = sum(1 for lm in visibility_check_landmarks if lm.visibility < 0.5)
            if low_vis_count >= 2:
                low_visibility = True
            
            if not low_visibility:
                # Record data
                row = [frame_count, timestamp_ms]
                for idx in recorded_landmarks:
                    lm = landmarks_res[idx]
                    row.extend([lm.x, lm.y, lm.z, lm.visibility])
                
                # Add rotations to CSV (Yaw, Pitch, Roll) for the 4 key joints
                # get_pose_rotations returns (yaw, pitch, roll, basis)
                pose_world_landmarks = detection_result.pose_world_landmarks[0]
                rotations = get_pose_rotations(pose_world_landmarks)
                for joint in ['l_sh', 'l_el', 'r_sh', 'r_el']:
                    y, p, r, _ = rotations[joint]
                    row.extend([y, p, r])
                
                csv_writer.writerow(row)
    else:
        # No pose detected is also a form of low visibility/quality
        low_visibility = True

    # STEP 5: Process the detection result. Visualize it.
    annotated_image = draw_landmarks_on_image(rgb_frame, detection_result, low_visibility)

    # Show the frame
    window_name = 'Pose Landmarker'
    cv2.imshow(window_name, cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

    if cv2.waitKey(1) & 0xFF == ord('q') or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
      break

  csv_file.close()
  cap.release()
  cv2.destroyAllWindows()
  detector.close()


def select_file() -> tuple[Optional[str], str]:
  """Shows a dialog to select a video file or use webcam and hardware delegate."""
  layout = [
      [sg.Text('Select a video file or use webcam for analysis')],
      [sg.Input(key='-FILE-'), sg.FileBrowse(file_types=(("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")))],
      [sg.Text('Hardware:')],
      [sg.Radio('CPU', "DELEGATE", default=True, key='-CPU-'), 
       sg.Radio('GPU', "DELEGATE", key='-GPU-')],
      [sg.Button('Use Video'), sg.Button('Use Webcam'), sg.Button('Close')]
  ]

  window = sg.Window('Pose Landmarker Setup', layout)
  event, values = window.read()
  window.close()

  delegate = 'gpu' if values.get('-GPU-') else 'cpu'

  if event == 'OK':
    return values['-FILE-'], delegate
  if event == 'Use Webcam':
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
  args = parser.parse_args(argv)

  model_path = args.model or hf_hub_download(
      repo_id=MODEL_REPO, filename=MODEL_FILENAME)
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

  run(model_path, video_source, DELEGATES[delegate_str])


if __name__ == '__main__':
  main()
