import argparse
import base64
import csv
import math
import time
import tkinter as tk
from pathlib import Path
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


def calculate_preview_size(frame_width, frame_height, max_width, max_height):
  """Fit a source frame within screen bounds without enlarging it."""
  scale = min(1, max_width / frame_width, max_height / frame_height)
  return max(1, int(round(frame_width * scale))), max(1, int(round(frame_height * scale)))


def fit_preview_frame(frame, canvas_width, canvas_height):
  """Resize a frame to a canvas while preserving its aspect ratio."""
  frame_height, frame_width = frame.shape[:2]
  canvas_width, canvas_height = max(1, int(canvas_width)), max(1, int(canvas_height))
  scale = min(canvas_width / frame_width, canvas_height / frame_height)
  width = max(1, min(canvas_width, int(round(frame_width * scale))))
  height = max(1, min(canvas_height, int(round(frame_height * scale))))
  if (width, height) != (frame_width, frame_height):
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    frame = cv2.resize(frame, (width, height), interpolation=interpolation)
  canvas = np.zeros((canvas_height, canvas_width, 3), dtype=frame.dtype)
  x, y = (canvas_width - width) // 2, (canvas_height - height) // 2
  canvas[y:y + height, x:x + width] = frame
  return canvas


def get_screen_work_area(root):
  """Return the desktop work area, falling back to Tk's screen dimensions."""
  try:
    import ctypes
    from ctypes import wintypes

    rect = wintypes.RECT()
    if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
      return rect.right - rect.left, rect.bottom - rect.top
  except Exception:
    pass
  return root.winfo_screenwidth(), root.winfo_screenheight()


class VideoPreview:
  """Resizable Tk preview that letterboxes frames and supports fullscreen."""

  def __init__(self, frame_width, frame_height):
    self.root = tk.Tk()
    screen_width, screen_height = get_screen_work_area(self.root)
    max_width, max_height = int(screen_width * 0.9), int(screen_height * 0.82)
    width, height = calculate_preview_size(frame_width, frame_height, max_width, max_height)
    self.windowed_geometry = f'{width}x{height}'
    self.root.title('Pose Landmarker')
    self.root.geometry(self.windowed_geometry)
    self.canvas = tk.Canvas(self.root, background='black', highlightthickness=0)
    self.canvas.pack(fill=tk.BOTH, expand=True)
    self.image_item = None
    self.photo = None
    self.closed = False
    self.fullscreen = False
    self.root.protocol('WM_DELETE_WINDOW', self.close)
    self.root.bind_all('<KeyPress-q>', self.close)
    self.root.bind_all('<KeyPress-Q>', self.close)
    self.root.bind_all('<F11>', self.toggle_fullscreen)
    self.root.bind_all('<KeyPress-f>', self.toggle_fullscreen)
    self.root.bind_all('<KeyPress-F>', self.toggle_fullscreen)
    self.root.bind_all('<Escape>', self.leave_fullscreen)

  def toggle_fullscreen(self, _event=None):
    self.fullscreen = not self.fullscreen
    self.root.attributes('-fullscreen', self.fullscreen)
    if not self.fullscreen:
      self.root.geometry(self.windowed_geometry)
    return 'break'

  def leave_fullscreen(self, _event=None):
    if self.fullscreen:
      self.fullscreen = False
      self.root.attributes('-fullscreen', False)
      self.root.geometry(self.windowed_geometry)
    return 'break'

  def close(self, _event=None):
    if not self.closed:
      self.closed = True
      self.root.destroy()
    return 'break'

  def show(self, frame):
    if self.closed:
      return False
    try:
      self.root.update_idletasks()
      canvas_frame = fit_preview_frame(frame, self.canvas.winfo_width(), self.canvas.winfo_height())
      bgr_frame = cv2.cvtColor(canvas_frame, cv2.COLOR_RGB2BGR)
      success, encoded = cv2.imencode('.png', bgr_frame)
      if success:
        data = base64.b64encode(encoded.tobytes()).decode('ascii')
        self.photo = tk.PhotoImage(data=data, format='png', master=self.root)
        if self.image_item is None:
          self.image_item = self.canvas.create_image(0, 0, anchor='nw', image=self.photo)
        else:
          self.canvas.itemconfigure(self.image_item, image=self.photo)
      self.root.update()
    except tk.TclError:
      try:
        root_exists = self.root.winfo_exists()
      except tk.TclError:
        root_exists = False
      if root_exists:
        raise
      self.closed = True
    return not self.closed


def _unit_vector(vector):
  """Return a finite unit vector, or None when its direction is undefined."""
  vector = np.asarray(vector, dtype=float)
  if vector.shape != (3,) or not np.isfinite(vector).all():
    return None
  length = np.linalg.norm(vector)
  if not np.isfinite(length) or length < 1e-6:
    return None
  return vector / length


def _rotation_between(source, target):
  """Return the shortest-arc rotation mapping one unit direction to another."""
  source = _unit_vector(source)
  target = _unit_vector(target)
  if source is None or target is None:
    return None
  cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
  cross = np.cross(source, target)
  sine = np.linalg.norm(cross)
  if sine < 1e-8:
    if cosine > 0:
      return np.eye(3)
    reference = np.eye(3)[np.argmin(np.abs(source))]
    axis = _unit_vector(np.cross(source, reference))
    return 2 * np.outer(axis, axis) - np.eye(3)
  skew = np.array([[0, -cross[2], cross[1]],
                   [cross[2], 0, -cross[0]],
                   [-cross[1], cross[0], 0]])
  rotation = np.eye(3) + skew + skew @ skew * ((1 - cosine) / (sine * sine))
  return rotation if np.isfinite(rotation).all() else None


def _make_frame(y_axis, x_hint):
  """Build a right-handed orthonormal frame with Y along the bone."""
  y_axis = _unit_vector(y_axis)
  if y_axis is None:
    return None
  x_axis = _unit_vector(x_hint - np.dot(x_hint, y_axis) * y_axis)
  if x_axis is None:
    return None
  z_axis = _unit_vector(np.cross(x_axis, y_axis))
  if z_axis is None:
    return None
  x_axis = _unit_vector(np.cross(y_axis, z_axis))
  return np.column_stack((x_axis, y_axis, z_axis))


def _rotation_to_euler_zxy(rotation):
  """Decompose a rotation as Rz(yaw) @ Rx(pitch) @ Ry(roll), in degrees."""
  if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
    return None
  pitch = np.arcsin(np.clip(rotation[2, 1], -1.0, 1.0))
  if abs(np.cos(pitch)) < 1e-7:
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    roll = 0.0
  else:
    yaw = np.arctan2(-rotation[0, 1], rotation[1, 1])
    roll = np.arctan2(-rotation[2, 0], rotation[2, 2])
  return tuple(float(value) for value in np.degrees((yaw, pitch, roll)))


def calculate_rotations(origin, target, ref_basis, aux_direction=None, rest_basis=None):
  """Calculate a bone's rotation relative to its parent's T-pose frame.

  ``ref_basis`` is the parent's world-space XYZ basis. ``rest_basis`` is the
  bone's neutral orientation in that parent frame. A hand direction can define
  forearm twist; if it is degenerate, the shortest-arc rest alignment is used.
  Returns yaw, pitch, roll and the world-space bone basis, or four Nones when
  the pose geometry is invalid. Angles use the Z-X-Y Euler convention.
  """
  try:
    parent_rotation = np.column_stack(ref_basis)
    if (parent_rotation.shape != (3, 3) or not np.isfinite(parent_rotation).all()
        or not np.allclose(parent_rotation.T @ parent_rotation, np.eye(3), atol=1e-5)):
      return None, None, None, None
    rest_rotation = np.eye(3) if rest_basis is None else np.asarray(rest_basis, dtype=float)
    if (rest_rotation.shape != (3, 3) or not np.isfinite(rest_rotation).all()
        or not np.allclose(rest_rotation.T @ rest_rotation, np.eye(3), atol=1e-5)
        or np.linalg.det(rest_rotation) < 0.999):
      return None, None, None, None
    bone_world = np.array([target.x - origin.x, target.y - origin.y, target.z - origin.z])
    bone_direction = _unit_vector(parent_rotation.T @ bone_world)
    if bone_direction is None:
      return None, None, None, None

    current_rotation = None
    if aux_direction is not None:
      aux_parent = parent_rotation.T @ np.asarray(aux_direction, dtype=float)
      aux_unit = _unit_vector(aux_parent)
      if aux_unit is not None:
        x_axis = _unit_vector(np.cross(bone_direction, aux_unit))
        if x_axis is not None:
          current_rotation = _make_frame(bone_direction, x_axis)
    if current_rotation is None:
      alignment = _rotation_between(rest_rotation[:, 1], bone_direction)
      if alignment is None:
        return None, None, None, None
      current_rotation = alignment @ rest_rotation

    delta = current_rotation @ rest_rotation.T
    angles = _rotation_to_euler_zxy(delta)
    if angles is None:
      return None, None, None, None
    world_basis = parent_rotation @ current_rotation
    return (*angles, tuple(world_basis[:, index] for index in range(3)))
  except (AttributeError, TypeError, ValueError, np.linalg.LinAlgError):
    return None, None, None, None


def draw_bone(img, start, end, basis):
  """Draw a wireframe box with local X/Y/Z edges in RGB red/green/blue."""
  x_axis, _, z_axis = basis
  length = math.hypot(end[0] - start[0], end[1] - start[1])
  if length < 1 or not all(math.isfinite(v) for axis in (x_axis, z_axis) for v in axis):
      return

  radius = 10
  corners = [(sx, sz) for sx, sz in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
  rings = [[(int(point[0] + radius * (sx * x_axis[0] + sz * z_axis[0])),
             int(point[1] + radius * (sx * x_axis[1] + sz * z_axis[1])))
            for sx, sz in corners] for point in (start, end)]
  for i in range(4):
      j = (i + 1) % 4
      ring_color = (0, 0, 255) if i % 2 == 0 else (255, 0, 0)
      for ring in rings:
          cv2.line(img, ring[i], ring[j], ring_color, 1, cv2.LINE_AA)
      cv2.line(img, rings[0][i], rings[1][i], (0, 255, 0), 1, cv2.LINE_AA)


def calculate_torso_basis(world):
    """Return the shoulder-oriented torso basis, or None for invalid geometry."""
    points = [(world[i].x, world[i].y, world[i].z) for i in (11, 12, 23, 24)]
    if not all(math.isfinite(v) for point in points for v in point):
        return None
    left, right, left_hip, right_hip = points
    y = tuple((left[i] + right[i] - left_hip[i] - right_hip[i]) / 2 for i in range(3))
    length = math.hypot(*y)
    if not math.isfinite(length) or length < 1e-6:
        return None
    y = tuple(v / length for v in y)
    shoulder = tuple(a - b for a, b in zip(left, right))
    z = (shoulder[1] * y[2] - shoulder[2] * y[1],
         shoulder[2] * y[0] - shoulder[0] * y[2],
         shoulder[0] * y[1] - shoulder[1] * y[0])
    length = math.hypot(*z)
    if not math.isfinite(length) or length < 1e-6:
        return None
    z = tuple(v / length for v in z)
    x = (y[1] * z[2] - y[2] * z[1],
         y[2] * z[0] - y[0] * z[2],
         y[0] * z[1] - y[1] * z[0])
    return x, y, z


def calculate_spine_twist(world):
    """Estimate shoulder twist relative to the pelvis in degrees.

    Positive twist rotates the right-to-left hip axis toward the cross product
    of the hip-to-shoulder axis and the hip axis. This is not vertebral motion.
    """
    def point(index):
        lm = world[index]
        return (lm.x, lm.y, lm.z)

    def sub(a, b):
        return tuple(x - y for x, y in zip(a, b))

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0])

    def unit(v):
        length = math.sqrt(dot(v, v))
        if not math.isfinite(length) or length < 1e-6:
            return None
        return tuple(x / length for x in v)

    points = [point(i) for i in (11, 12, 23, 24)]
    if not all(math.isfinite(v) for p in points for v in p):
        return None
    left_shoulder, right_shoulder, left_hip, right_hip = points
    shoulder_mid = tuple((a + b) / 2 for a, b in zip(left_shoulder, right_shoulder))
    hip_mid = tuple((a + b) / 2 for a, b in zip(left_hip, right_hip))
    axis = unit(sub(shoulder_mid, hip_mid))
    if axis is None:
        return None
    def projected_unit(v):
        along = dot(v, axis)
        return unit(tuple(x - along * a for x, a in zip(v, axis)))

    hips = projected_unit(sub(left_hip, right_hip))
    shoulders = projected_unit(sub(left_shoulder, right_shoulder))
    if hips is None or shoulders is None:
        return None
    return math.degrees(math.atan2(dot(cross(hips, shoulders), axis), dot(hips, shoulders)))


def get_pose_rotations(pose_world_landmarks):
    """Return T-pose-relative rotations for each arm bone.

    The torso frame is the root. T-pose upper arms point laterally, with local
    X along side-specific depth and local Z along the torso's upward axis.
    Elbow rotations are relative to the measured upper-arm frame.
    """
    unavailable = (None, None, None, None)
    torso_basis = calculate_torso_basis(pose_world_landmarks)
    if torso_basis is None:
        return {joint: unavailable for joint in ('l_sh', 'l_el', 'r_sh', 'r_el')}

    def side_rotations(shoulder_idx, elbow_idx, wrist_idx, pinky_idx, thumb_idx, side):
        # In the T-pose, bone Y points outwards; X follows local depth and Z is up.
        rest_upper = np.column_stack((side * np.array([0, 0, 1]),
                                      side * np.array([1, 0, 0]),
                                      np.array([0, 1, 0])))
        upper = calculate_rotations(pose_world_landmarks[shoulder_idx],
                                    pose_world_landmarks[elbow_idx],
                                    torso_basis, rest_basis=rest_upper)
        if upper[3] is None:
            return upper, unavailable
        hand_direction = np.array([
            pose_world_landmarks[thumb_idx].x - pose_world_landmarks[pinky_idx].x,
            pose_world_landmarks[thumb_idx].y - pose_world_landmarks[pinky_idx].y,
            pose_world_landmarks[thumb_idx].z - pose_world_landmarks[pinky_idx].z,
        ])
        lower = calculate_rotations(pose_world_landmarks[elbow_idx],
                                    pose_world_landmarks[wrist_idx],
                                    upper[3], aux_direction=hand_direction,
                                    rest_basis=np.eye(3))
        return upper, lower

    left_upper, left_lower = side_rotations(11, 13, 15, 17, 21, 1)
    right_upper, right_lower = side_rotations(12, 14, 16, 18, 22, -1)
    return {'l_sh': left_upper, 'l_el': left_lower,
            'r_sh': right_upper, 'r_el': right_lower}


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
  # 17/18: pinkies, 19/20: index fingers, 21/22: thumbs
  landmarks = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
  connections = [
      (11, 12),  # Shoulders
      (11, 13), (13, 15),  # Left arm
      (12, 14), (14, 16),  # Right arm
      (15, 17), (15, 19), (15, 21),  # Left hand
      (16, 18), (16, 20), (16, 22)   # Right hand
  ]

  rotation_labels = []
  for i in range(len(pose_landmarks_list)):
    pose_landmarks = pose_landmarks_list[i]
    pose_world_landmarks = pose_world_landmarks_list[i]
    pose_prefix = f'POSE {i + 1} | ' if len(pose_landmarks_list) > 1 else ''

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
      cv2.line(annotated_image, start_point, end_point, (255, 255, 0), 1)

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
      
      # Bone confidence as average visibility of both landmarks
      confidence = (pose_world_landmarks[start_idx].visibility + pose_world_landmarks[end_idx].visibility) / 2.0
      
      x_pixel = int(lm_start.x * width)
      y_pixel = int(lm_start.y * height)

      lm_end = pose_landmarks[end_idx]
      end_point = (int(lm_end.x * width), int(lm_end.y * height))
      if basis is not None:
        draw_bone(annotated_image, (x_pixel, y_pixel), end_point, basis)

      if all(angle is not None and math.isfinite(angle) for angle in (yaw, pitch, roll)):
        angle_text = f'Y:{yaw:.1f} P:{pitch:.1f} R:{roll:.1f}'
      else:
        angle_text = 'Y:-- P:-- R:--'

      rotation_labels.append(f'{pose_prefix}{label} ({confidence:.2f}) {angle_text}')

    spine_twist = calculate_spine_twist(pose_world_landmarks)
    spine_visibility = min(pose_world_landmarks[idx].visibility for idx in (11, 12, 23, 24))
    if spine_twist is not None and spine_visibility >= 0.5:
      shoulder_mid = (int((pose_landmarks[11].x + pose_landmarks[12].x) * width / 2),
                      int((pose_landmarks[11].y + pose_landmarks[12].y) * height / 2))
      hip_mid = (int((pose_landmarks[23].x + pose_landmarks[24].x) * width / 2),
                 int((pose_landmarks[23].y + pose_landmarks[24].y) * height / 2))
      torso_basis = calculate_torso_basis(pose_world_landmarks)
      if torso_basis is not None:
        draw_bone(annotated_image, hip_mid, shoulder_mid, torso_basis)
      rotation_labels.append(
          f'{pose_prefix}TORSO TWIST ({spine_visibility:.2f}): {spine_twist:.1f}')

  if rotation_labels:
    margin = max(4, int(min(width, height) * 0.02))
    available_height = max(1, height - 2 * margin)
    line_spacing = min(30, available_height / len(rotation_labels))
    font_scale = min(0.6, max(0.1, line_spacing / 36))
    available_width = max(1, width - 2 * margin)
    longest_label = max(len(label) for label in rotation_labels)
    font_scale = max(0.1, min(font_scale, available_width / (longest_label * 12)))
    thickness = 2 if font_scale >= 0.45 else 1
    for index, label in enumerate(rotation_labels):
      position = (margin, margin + int((index + 1) * line_spacing))
      cv2.putText(annotated_image, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                  font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
      cv2.putText(annotated_image, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                  font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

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

  if isinstance(cap_source, int):
    csv_path = 'pose_data.csv'
  else:
    video_path = Path(video_source)
    csv_path = video_path.with_name(f'{video_path.stem}_data.csv')
  csv_file = open(csv_path, mode='w', newline='')
  csv_writer = csv.writer(csv_file)
  
  # Create CSV header: frame, timestamp, then world x, y, z, visibility for specific landmarks (11-20)
  # Also include rotations for shoulders and elbows
  header = ['frame', 'timestamp']
  recorded_landmarks = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
  for i in recorded_landmarks:
      header.extend([f'x{i}', f'y{i}', f'z{i}', f'v{i}'])
  
  for joint in ['l_sh', 'l_el', 'r_sh', 'r_el']:
      header.extend([f'{joint}_yaw', f'{joint}_pitch', f'{joint}_roll'])
  header.append('spine_twist')
  
  csv_writer.writerow(header)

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
    if detection_result.pose_world_landmarks:
        for landmarks_res in detection_result.pose_world_landmarks:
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
                rotations = get_pose_rotations(landmarks_res)
                for joint in ['l_sh', 'l_el', 'r_sh', 'r_el']:
                    y, p, r, _ = rotations[joint]
                    row.extend([y, p, r])
                spine_twist = calculate_spine_twist(landmarks_res)
                if min(landmarks_res[idx].visibility for idx in (11, 12, 23, 24)) < 0.5:
                    spine_twist = None
                row.append(spine_twist)
                
                csv_writer.writerow(row)
    else:
        # No pose detected is also a form of low visibility/quality
        low_visibility = True

    # STEP 5: Process the detection result. Visualize it.
    annotated_image = draw_landmarks_on_image(rgb_frame, detection_result, low_visibility)

    # Create one resizable preview for both video files and camera streams.
    if preview is None:
      preview = VideoPreview(annotated_image.shape[1], annotated_image.shape[0])
    if not preview.show(annotated_image):
      break

  csv_file.close()
  cap.release()
  if preview is not None:
    preview.close()
  detector.close()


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
