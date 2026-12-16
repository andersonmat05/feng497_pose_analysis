import math

import cv2
import numpy as np


_POSE_CONNECTIONS = (
    (0, 1), (1, 3), (0, 2), (2, 4), (0, 5), (5, 7), (7, 9),
    (5, 6), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29),
    (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32),
    (28, 32))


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


def draw_world_skeleton(img, world_landmarks, guide_points=None):
  """Draw the detected pose and an optional template in the 3D inset."""
  height, width = img.shape[:2]
  points = {}
  confidences = {}
  for index, landmark in enumerate(world_landmarks[:33]):
    if not 11 <= index <= 24:
      continue
    try:
      point = np.asarray((landmark.x, landmark.y, landmark.z), dtype=float)
    except (AttributeError, TypeError, ValueError):
      continue
    if point.shape != (3,) or not np.isfinite(point).all():
      continue
    try:
      confidence = float(getattr(landmark, 'visibility', 0.0))
    except (TypeError, ValueError):
      confidence = 0.0
    points[index] = point
    confidences[index] = (float(np.clip(confidence, 0.0, 1.0))
                          if math.isfinite(confidence) else 0.0)
  if not points:
    return

  hip_points = [points[index] for index in (23, 24) if index in points]
  origin = np.mean(hip_points, axis=0) if hip_points else np.mean(list(points.values()), axis=0)
  yaw, pitch = math.radians(25), math.radians(15)
  cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
  cos_pitch, sin_pitch = math.cos(pitch), math.sin(pitch)
  projected = {}
  for index, point in points.items():
    x, y, z = point - origin
    camera_x = cos_yaw * x - sin_yaw * z
    camera_depth = sin_yaw * x + cos_yaw * z
    camera_y = cos_pitch * y - sin_pitch * camera_depth
    projected[index] = (camera_x, camera_y)

  inset_width = max(1, int(width * 0.4))
  inset_height = max(1, int(height * 0.6))
  margin = max(2, int(min(width, height) * 0.02))
  inner_width = max(1, inset_width - 2 * margin)
  inner_height = max(1, inset_height - 2 * margin)
  reference_size = 2.0
  scale = min(inner_width / reference_size, inner_height / reference_size)
  center_x = width - margin - inset_width / 2
  center_y = margin + inset_height / 2
  pixels = {
      index: (int(round(center_x + point[0] * scale)),
              int(round(center_y + point[1] * scale)))
      for index, point in projected.items()}

  grid_corners = [(cos_yaw * x - sin_yaw * z,
                   -sin_pitch * (sin_yaw * x + cos_yaw * z))
                  for x in (-1, 1) for z in (-1, 1)]
  max_grid_x = max(abs(point[0]) for point in grid_corners)
  max_grid_y = max(abs(point[1]) for point in grid_corners)
  grid_extent = min(inner_width * 0.45 / max_grid_x,
                    inner_height * 0.45 / max_grid_y)
  grid_color = (64, 64, 64)
  x_axis_color = (255, 0, 0)
  y_axis_color = (0, 255, 0)
  grid_levels = (-1, -0.5, 0, 0.5, 1)
  line_thickness = max(1, int(round(min(width, height) / 480)))

  def grid_pixel(x, z):
    camera_x = cos_yaw * x - sin_yaw * z
    camera_depth = sin_yaw * x + cos_yaw * z
    camera_y = -sin_pitch * camera_depth
    return (int(round(center_x + camera_x * grid_extent)),
            int(round(center_y + camera_y * grid_extent)))

  for level in grid_levels:
    depth_axis_color = y_axis_color if level == 0 else grid_color
    x_axis_line_color = x_axis_color if level == 0 else grid_color
    cv2.line(img, grid_pixel(level, -1), grid_pixel(level, 1),
             depth_axis_color, line_thickness, cv2.LINE_AA)
    cv2.line(img, grid_pixel(-1, level), grid_pixel(1, level),
             x_axis_line_color, line_thickness, cv2.LINE_AA)

  for start, end in _POSE_CONNECTIONS:
    if start not in pixels or end not in pixels:
      continue
    confidence = (confidences[start] + confidences[end]) / 2
    color = (int(round(255 * (1 - confidence))), int(round(255 * confidence)), 0)
    cv2.line(img, pixels[start], pixels[end], color, line_thickness, cv2.LINE_AA)

  if guide_points:
    def guide_pixel(point):
      x, y, z = point - origin
      camera_x = cos_yaw * x - sin_yaw * z
      camera_depth = sin_yaw * x + cos_yaw * z
      camera_y = cos_pitch * y - sin_pitch * camera_depth
      return (int(round(center_x + camera_x * scale)),
              int(round(center_y + camera_y * scale)))

    guide_pixels = {index: guide_pixel(point) for index, point in guide_points.items()}
    # Dashed blue segments let the confidence-colored pose remain visible.
    for start, end in _POSE_CONNECTIONS:
      if start not in guide_pixels or end not in guide_pixels:
        continue
      a, b = np.array(guide_pixels[start]), np.array(guide_pixels[end])
      length = float(np.linalg.norm(b - a))
      dash = max(3, 5 * line_thickness)
      if length < 1:
        continue
      for offset in range(0, int(length) + 1, dash * 2):
        p = a + (b - a) * (offset / length)
        q = a + (b - a) * (min(offset + dash, length) / length)
        cv2.line(img, tuple(np.rint(p).astype(int)), tuple(np.rint(q).astype(int)),
                 (0, 0, 255), max(1, line_thickness), cv2.LINE_AA)

  radius = max(1, int(round(min(width, height) / 320)))
  for index, pixel in pixels.items():
    confidence = confidences[index]
    color = (int(round(255 * (1 - confidence))), int(round(255 * confidence)), 0)
    cv2.circle(img, pixel, radius, color, -1, cv2.LINE_AA)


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


def calculate_spine_rotations(world):
    """Return spine yaw, pitch, roll and torso basis relative to the pelvis."""
    unavailable = (None, None, None, None)
    try:
        torso_basis = calculate_torso_basis(world)
        if torso_basis is None:
            return unavailable

        left_hip, right_hip = world[23], world[24]
        hip_axis = np.array([left_hip.x - right_hip.x,
                             left_hip.y - right_hip.y,
                             left_hip.z - right_hip.z])
        world_up = np.array([0.0, 1.0, 0.0])
        pelvis_x = _unit_vector(hip_axis - np.dot(hip_axis, world_up) * world_up)
        if pelvis_x is None:
            return unavailable
        pelvis_z = _unit_vector(np.cross(pelvis_x, world_up))
        if pelvis_z is None:
            return unavailable
        pelvis_x = _unit_vector(np.cross(world_up, pelvis_z))
        if pelvis_x is None:
            return unavailable

        pelvis_rotation = np.column_stack((pelvis_x, world_up, pelvis_z))
        torso_rotation = np.column_stack(torso_basis)
        angles = _rotation_to_euler_zxy(pelvis_rotation.T @ torso_rotation)
        if angles is None:
            return unavailable
        return (*angles, torso_basis)
    except (AttributeError, IndexError, TypeError, ValueError, np.linalg.LinAlgError):
        return unavailable


def template_skeleton(world, template):
    """Reconstruct template torso and arms using the person's bone lengths."""
    def matrix(joint):
        angles = [float(template['rotations'][f'{joint}_{axis}'])
                  for axis in ('yaw', 'pitch', 'roll')]
        if not all(math.isfinite(angle) for angle in angles):
            raise ValueError('Invalid template rotation')
        yaw, pitch, roll = np.radians(angles)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        ry = np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]])
        return rz @ rx @ ry

    try:
        points = {i: np.array([world[i].x, world[i].y, world[i].z], dtype=float)
                  for i in (11, 12, 13, 14, 15, 16, 23, 24)}
        if not all(np.isfinite(point).all() for point in points.values()):
            return None
        hip_mid = (points[23] + points[24]) / 2
        shoulder_mid = (points[11] + points[12]) / 2
        torso_length = np.linalg.norm(shoulder_mid - hip_mid)
        shoulder_width = np.linalg.norm(points[11] - points[12])
        up = np.array([0.0, 1.0, 0.0])
        hip_axis = points[23] - points[24]
        pelvis_x = _unit_vector(hip_axis - np.dot(hip_axis, up) * up)
        if pelvis_x is None or min(torso_length, shoulder_width) < 1e-6:
            return None
        pelvis_z = _unit_vector(np.cross(pelvis_x, up))
        if pelvis_z is None:
            return None
        pelvis = np.column_stack((pelvis_x, up, pelvis_z))
        torso = pelvis @ matrix('spine')
        target_mid = hip_mid + torso[:, 1] * torso_length
        guide = {23: points[23], 24: points[24],
                 11: target_mid + torso[:, 0] * shoulder_width / 2,
                 12: target_mid - torso[:, 0] * shoulder_width / 2}
        for side, shoulder, elbow, wrist, sign in (
                ('l', 11, 13, 15, 1), ('r', 12, 14, 16, -1)):
            upper_length = np.linalg.norm(points[elbow] - points[shoulder])
            lower_length = np.linalg.norm(points[wrist] - points[elbow])
            if min(upper_length, lower_length) < 1e-6:
                return None
            rest = np.column_stack((sign * np.array([0, 0, 1]),
                                    sign * np.array([1, 0, 0]),
                                    np.array([0, 1, 0])))
            upper = torso @ matrix(f'{side}_sh') @ rest
            guide[elbow] = guide[shoulder] + upper[:, 1] * upper_length
            lower = upper @ matrix(f'{side}_el')
            guide[wrist] = guide[elbow] + lower[:, 1] * lower_length
        return guide
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return None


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


def draw_landmarks_on_image(rgb_image, detection_result, pose_rotations, low_visibility=False,
                            pose_matches=None, pose_names=None, pose_cues=None,
                            pose_templates=None):
  pose_landmarks_list = detection_result.pose_landmarks
  pose_world_landmarks_list = detection_result.pose_world_landmarks
  annotated_image = np.copy(rgb_image)
  height, width, _ = annotated_image.shape

  font = cv2.FONT_HERSHEY_SIMPLEX
  resolution_scale = max(0.1, min(width, height) / 480)
  font_scale = 0.8 * resolution_scale
  thickness = max(1, int(round(2 * resolution_scale)))
  if low_visibility:
    text = "Low Visibility"
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (width - text_size[0]) // 2
    cv2.putText(annotated_image, text, (text_x, int(50 * resolution_scale)), font, font_scale,
                (255, 0, 0), thickness, cv2.LINE_AA)

  # Define specific landmarks and connections for shoulders, arms, and hands
  # 11: L shoulder, 12: R shoulder, 13: L elbow, 14: R elbow, 15: L wrist, 16: R wrist
  # 17/18: pinkies, 19/20: index fingers, 21/22: thumbs
  landmarks = [11, 12, 13, 14, 15, 16]

  rotation_labels = []
  for i in range(len(pose_landmarks_list)):
    pose_landmarks = pose_landmarks_list[i]
    pose_world_landmarks = pose_world_landmarks_list[i]
    pose_prefix = f'POSE {i + 1} | ' if len(pose_landmarks_list) > 1 else ''

    height, width, _ = annotated_image.shape
    template = pose_templates[i] if pose_templates and i < len(pose_templates) else None
    guide = template_skeleton(pose_world_landmarks, template) if template else None
    if guide is None:
      draw_world_skeleton(annotated_image, pose_world_landmarks)
    else:
      draw_world_skeleton(annotated_image, pose_world_landmarks, guide)

    # Draw specific landmarks
    for idx in landmarks:
      landmark = pose_landmarks[idx]
      x_pixel = int(landmark.x * width)
      y_pixel = int(landmark.y * height)
      cv2.circle(annotated_image, (x_pixel, y_pixel), 3, (255, 255, 0), -1)

    # Draw yaw/pitch at joints using rotations calculated by pose analysis
    rotations = pose_rotations[i]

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

    spine_yaw, spine_pitch, spine_roll, spine_basis = calculate_spine_rotations(
        pose_world_landmarks)
    spine_visibility = min(pose_world_landmarks[idx].visibility for idx in (11, 12, 23, 24))
    if spine_visibility >= 0.5:
      shoulder_mid = (int((pose_landmarks[11].x + pose_landmarks[12].x) * width / 2),
                      int((pose_landmarks[11].y + pose_landmarks[12].y) * height / 2))
      hip_mid = (int((pose_landmarks[23].x + pose_landmarks[24].x) * width / 2),
                 int((pose_landmarks[23].y + pose_landmarks[24].y) * height / 2))
      if spine_basis is not None:
        draw_bone(annotated_image, hip_mid, shoulder_mid, spine_basis)
      if all(angle is not None and math.isfinite(angle)
             for angle in (spine_yaw, spine_pitch, spine_roll)):
        spine_text = f'Y:{spine_yaw:.1f} P:{spine_pitch:.1f} R:{spine_roll:.1f}'
      else:
        spine_text = 'Y:-- P:-- R:--'
      rotation_labels.append(
          f'{pose_prefix}SPINE ({spine_visibility:.2f}) {spine_text}')

    if not pose_cues and pose_matches and i < len(pose_matches) and pose_matches[i] is not None:
      pose_id, similarity = pose_matches[i]
      rotation_labels.append(f'{pose_prefix}MATCH ID:{pose_id} SIM:{similarity:.2f}')

  if rotation_labels:
    margin = max(4, int(min(width, height) * 0.02))
    available_height = max(1, height - 2 * margin)
    line_spacing = min(15 * resolution_scale, available_height / len(rotation_labels))
    available_width = max(1, width - 2 * margin)
    longest_label = max(len(label) for label in rotation_labels)
    font_scale = min(0.8 * resolution_scale, line_spacing / 36,
                     available_width / (longest_label * 12))
    thickness = max(1, int(round(2 * resolution_scale)))
    outline_thickness = thickness + max(2, int(round(4 * resolution_scale)))
    for index, label in enumerate(rotation_labels):
      position = (margin, margin + int((index + 1) * line_spacing))
      cv2.putText(annotated_image, label, position, font, font_scale,
                  (0, 0, 0), outline_thickness, cv2.LINE_AA)
      cv2.putText(annotated_image, label, position, font, font_scale,
                  (255, 255, 255), thickness, cv2.LINE_AA)

  # Keep coaching separate from the diagnostic angles at the top of the frame.
  lines = []
  for i, name in enumerate(pose_names or ()):
    prefix = f'Person {i + 1}  ' if len(pose_names) > 1 else ''
    if name:
      match = pose_matches[i] if pose_matches and i < len(pose_matches) else None
      score = f'   {match[1] * 100:.0f}/100' if match else ''
      lines.append((f'{prefix}{name}{score}', 0.85))
    if pose_cues and i < len(pose_cues) and pose_cues[i]:
      lines.append(((prefix if not name else '') + pose_cues[i], 0.6))

  if lines:
    spacing = min(round(38 * resolution_scale), height // (2 * len(lines)))
    top = height - spacing * len(lines)
    cv2.rectangle(annotated_image, (0, top), (width, height), (16, 24, 32), -1)
    for index, (text, size) in enumerate(lines):
      scale = min(size * resolution_scale, spacing / 42)
      text_width = cv2.getTextSize(text, font, scale, thickness)[0][0]
      scale *= min(1, width * 0.94 / max(1, text_width))
      w, h = cv2.getTextSize(text, font, scale, thickness)[0]
      position = ((width - w) // 2, top + index * spacing + (spacing + h) // 2)
      color = (100, 235, 210) if size > 0.6 else (255, 255, 255)
      cv2.putText(annotated_image, text, position, font, scale, color, thickness, cv2.LINE_AA)

  return annotated_image
