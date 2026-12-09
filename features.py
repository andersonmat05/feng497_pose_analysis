"""Clinical features of one exercise repetition, following proposal Section 4.

All features use the shoulders (11, 12), elbows (13, 14), wrists (15, 16) and
hips (23, 24) of a ``datasets.common.Skeleton`` in MediaPipe world axes
(y points down, so "up" is -y).

Per frame:
  theta        angle between upper arm (shoulder→elbow) and trunk (shoulder→hip), same side
  elbow        angle at the elbow between the directions to shoulder and wrist (180° = straight)
  trunk_incl   angle between vertical and the hip-mid → shoulder-mid line
  elevation    rise of the shoulder above its neutral position / trunk length

Per repetition (``repetition_features``): peak angle, ROM (peak − neutral),
% of target, duration (movement start → return to neutral), mean and peak
angular velocity, and compensation relative to the neutral pose at the start:
maximum trunk-inclination change, maximum shoulder elevation, minimum elbow
angle. Smoothness is not defined in the proposal yet and is left out.
"""
import numpy as np

from datasets.common import INDEX

UP = np.array([0.0, -1.0, 0.0])

TARGET_PEAK = {'flexion': 150.0, 'abduction': 150.0, 'extension': 40.0}


def _angle(a, b):
  """Angle in degrees between row vectors a and b (NaN where undefined)."""
  norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
  with np.errstate(invalid='ignore', divide='ignore'):
    cosine = np.sum(a * b, axis=-1) / norms
  return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def smooth(values, window=5):
  """Centred moving average that keeps the length (edges use a shorter window)."""
  values = np.asarray(values, dtype=float)
  if window <= 1 or len(values) < 2:
    return values
  kernel = np.ones(window)
  padded_valid = np.convolve(np.isfinite(values).astype(float), kernel, mode='same')
  padded = np.convolve(np.nan_to_num(values), kernel, mode='same')
  with np.errstate(invalid='ignore', divide='ignore'):
    return np.where(padded_valid > 0, padded / padded_valid, np.nan)


def _points(skeleton, name):
  return skeleton.points[:, INDEX[name]]


def frame_features(skeleton, side):
  """Return per-frame theta, elbow, trunk inclination, trunk length and shoulder height."""
  shoulder = _points(skeleton, f'{side}_shoulder')
  elbow = _points(skeleton, f'{side}_elbow')
  wrist = _points(skeleton, f'{side}_wrist')
  hip = _points(skeleton, f'{side}_hip')
  shoulder_mid = (_points(skeleton, 'left_shoulder') + _points(skeleton, 'right_shoulder')) / 2
  hip_mid = (_points(skeleton, 'left_hip') + _points(skeleton, 'right_hip')) / 2
  trunk = shoulder_mid - hip_mid
  return {
      'theta': _angle(elbow - shoulder, hip - shoulder),
      'elbow': _angle(shoulder - elbow, wrist - elbow),
      'trunk_incl': _angle(trunk, np.broadcast_to(UP, trunk.shape)),
      'trunk_length': np.linalg.norm(trunk, axis=1),
      # Height relative to the hips so that whole-body sway does not count as a shrug.
      'shoulder_height': (shoulder - hip_mid) @ UP,
  }


def repetition_features(skeleton, side, exercise=None, neutral_frames=3,
                        onset_degrees=10.0, smoothing=5):
  """Summarise one repetition. ``side`` is the exercising arm ('left'/'right')."""
  per_frame = {key: smooth(value, smoothing) if key != 'trunk_length' else value
               for key, value in frame_features(skeleton, side).items()}
  theta = per_frame['theta']
  count = max(1, min(neutral_frames, len(theta)))
  neutral_theta = float(np.nanmean(theta[:count]))
  neutral_incl = float(np.nanmean(per_frame['trunk_incl'][:count]))
  neutral_height = float(np.nanmean(per_frame['shoulder_height'][:count]))
  trunk_length = float(np.nanmean(per_frame['trunk_length'][:count]))

  peak = float(np.nanmax(theta))
  moving = np.flatnonzero(theta > neutral_theta + onset_degrees)
  if len(moving):
    start, end = int(moving[0]), int(moving[-1])
  else:
    start, end = 0, len(theta) - 1
  dt = 1.0 / skeleton.fps
  omega = np.abs(np.diff(theta)) / dt
  active = omega[start:end] if end > start else omega
  target = TARGET_PEAK.get(exercise)
  return {
      'peak_angle': peak,
      'neutral_angle': neutral_theta,
      'rom': peak - neutral_theta,
      'rom_pct_target': 100.0 * peak / target if target else np.nan,
      'duration_s': (end - start + 1) * dt,
      'segment_s': len(theta) * dt,
      'mean_omega': float(np.nanmean(active)) if len(active) else np.nan,
      'peak_omega': float(np.nanmax(active)) if len(active) else np.nan,
      'trunk_lean_change': float(np.nanmax(np.abs(per_frame['trunk_incl'] - neutral_incl))),
      'shoulder_elevation': float(np.nanmax(per_frame['shoulder_height'] - neutral_height)
                                  / trunk_length),
      'elbow_min': float(np.nanmin(per_frame['elbow'][start:end + 1])),
  }


def symmetry_index(rom_left, rom_right):
  """SI = |ROM_L − ROM_R| / (0.5 (ROM_L + ROM_R)) × 100 %."""
  mean = 0.5 * (rom_left + rom_right)
  return float('nan') if mean == 0 else abs(rom_left - rom_right) / mean * 100.0
