"""Live exercise feedback: repetition count, current angle and corrective messages.

``ExerciseSession`` takes one MediaPipe result per frame (image landmarks in
pixels and their visibility) and keeps everything the live screen needs:

* the current shoulder angle θ, from 2D image coordinates as in the proposal;
* the repetition count (``repetitions.LiveRepetitionCounter`` on the wrist
  height signal, which stays stable when the arm comes towards the camera);
* warnings while the arm is moving (trunk lean, shoulder shrug, bent elbow),
  measured against the pose at the start of the repetition;
* when a repetition ends: correct or not, the error types, the 0–100 score
  and one message per error (``scoring.evaluate``, or the person's own
  reference with ``personal`` rules if one is given).

With ``calibration_reps=k`` the first k repetitions are not judged: they are
done under the therapist's eye and become the person's reference, and the
following ones are judged with the personal rules. On REHAB24-6 the fixed
Table 3 thresholds call almost every repetition incorrect, so calibration is
the recommended mode.

It does no drawing and needs no camera, so it can be tested and replayed on
recorded landmark CSVs. ``draw_feedback`` puts the state on a video frame.
"""
from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from datasets.common import NUM_LANDMARKS, Skeleton
from features import TARGET_PEAK, UP, frame_features
from personal import evaluate_personal, personal_rules, reference_from
from repetitions import COUNTER_SETTINGS, LiveRepetitionCounter
from scoring import Rules, evaluate

MESSAGES = {
    'tr': {
        'incomplete_range': 'Kolunu biraz daha yukarı kaldır',
        'trunk_lean': 'Gövdeni eğme, dik dur',
        'shoulder_elevation': 'Omzunu kulağına doğru kaldırma',
        'elbow_flexion': 'Dirseğini düz tut',
        'excessive_speed': 'Daha yavaş yap',
        'wrong_plane': 'Kolunu öne değil, yana kaldır',
        'correct': 'Doğru tekrar',
        'repetitions': 'Tekrar',
        'angle': 'Açı',
        'target': 'hedef',
        'not_visible': 'Kol ve gövde görünmüyor, kameraya tam gir',
        'calibration': 'Kalibrasyon',
    },
    'en': {
        'incomplete_range': 'Raise your arm a little higher',
        'trunk_lean': 'Keep your trunk upright',
        'shoulder_elevation': 'Do not shrug your shoulder',
        'elbow_flexion': 'Keep your elbow straight',
        'excessive_speed': 'Move more slowly',
        'wrong_plane': 'Raise the arm to the side, not to the front',
        'correct': 'Correct repetition',
        'repetitions': 'Reps',
        'angle': 'Angle',
        'target': 'target',
        'not_visible': 'Arm and trunk not visible, step into view',
        'calibration': 'Calibration',
    },
}
# Joints that must be seen (visibility ≥ 0.5) to measure the exercising arm.
_REQUIRED = {'left': (11, 12, 13, 15, 23, 24), 'right': (11, 12, 14, 16, 23, 24)}


@dataclass
class RepetitionResult:
  number: int
  start_frame: int
  end_frame: int
  correct: bool                 # None for a calibration repetition
  errors: list
  score: float
  features: dict
  messages: list


@dataclass
class Feedback:
  frame: int
  angle: float = float('nan')            # θ now (degrees, 2D)
  count: int = 0
  target: float = float('nan')
  visible: bool = False
  warnings: list = field(default_factory=list)   # live messages while moving
  finished: RepetitionResult = None              # set on the frame a repetition ends


class ExerciseSession:
  """One exercise set for one arm. Call ``update`` once per camera frame."""

  def __init__(self, exercise, arm, fps, rules=None, reference=None, language='tr',
               live_warning_frames=5, calibration_reps=0):
    if arm not in ('left', 'right'):
      raise ValueError("arm must be 'left' or 'right'")
    self.exercise = exercise
    self.arm = arm
    self.fps = float(fps)
    self.reference = reference
    self.calibration_reps = 0 if reference is not None else calibration_reps
    self.calibration = []
    self._rules_given = rules is not None
    if rules is None:
      rules = (personal_rules() if reference is not None or calibration_reps
               else Rules.for_exercise(exercise))
    self.rules = rules
    self.messages = MESSAGES[language]
    self.counter = LiveRepetitionCounter(fps, **COUNTER_SETTINGS.get(exercise, {}))
    self.points = []                  # per frame (33, 3), NaN when not seen
    self.visibility = []
    self.results = []
    self.arm_lengths = deque(maxlen=int(10 * fps))
    self.live_warning_frames = live_warning_frames
    self._streak = {}
    self._last_angle = float('nan')

  @property
  def calibrating(self):
    return len(self.calibration) < self.calibration_reps

  @property
  def target(self):
    if self.calibrating:
      return float('nan')
    if self.reference is not None:
      return self.reference['peak_angle'] + self.rules.target_peak
    return self.rules.target_peak if math.isfinite(self.rules.target_peak) else \
        TARGET_PEAK.get(self.exercise, float('nan'))

  def update(self, image_points=None, visibility=None):
    """Feed one frame: ``image_points`` (33, 3) in pixels (z ignored) or None if no pose."""
    frame = len(self.points)
    if image_points is None:
      points = np.full((NUM_LANDMARKS, 3), np.nan)
      vis = np.zeros(NUM_LANDMARKS)
    else:
      points = np.array(image_points, dtype=float)[:, :3].copy()
      points[:, 2] = 0.0                       # θ from 2D image coordinates
      vis = (np.ones(NUM_LANDMARKS) if visibility is None
             else np.asarray(visibility, dtype=float))
      points[vis < 0.5] = np.nan
    self.points.append(points)
    self.visibility.append(vis)
    visible = bool(np.all(vis[list(_REQUIRED[self.arm])] >= 0.5))
    feedback = Feedback(frame=frame, count=self.counter.count, target=self.target,
                        visible=visible)
    elevation = float('nan')
    if visible:
      current = frame_features(Skeleton(points[None], vis[None], self.fps), self.arm)
      feedback.angle = float(current['theta'][0])
      shoulder, wrist = points[_index(f'{self.arm}_shoulder')], points[_index(f'{self.arm}_wrist')]
      self.arm_lengths.append(float(np.linalg.norm(wrist - shoulder)))
      arm_length = float(np.percentile(self.arm_lengths, 95))
      if arm_length > 0:
        height = float((wrist - shoulder) @ UP)
        elevation = math.degrees(math.acos(max(-1.0, min(1.0, -height / arm_length))))
      feedback.warnings = self._live_warnings(frame)
    else:
      feedback.warnings = [self.messages['not_visible']]
    repetition = self.counter.update(elevation)
    if repetition is not None:
      feedback.finished = self._score(repetition)
      feedback.count = self.counter.count
    return feedback

  def finish(self):
    """End of the set: score a repetition that is still on its way down."""
    repetition = self.counter.flush()
    return self._score(repetition) if repetition is not None else None

  def _skeleton(self, start, end):
    return Skeleton(np.array(self.points[start:end + 1]), np.array(self.visibility[start:end + 1]),
                    self.fps)

  def _score(self, repetition):
    from features import repetition_features
    features = repetition_features(self._skeleton(repetition.start, repetition.end), self.arm,
                                   self.exercise)
    if self.calibrating:
      self.calibration.append(features)
      if not self.calibrating:
        self.reference = reference_from(self.calibration)
      result = RepetitionResult(len(self.results) + 1, repetition.start, repetition.end, None,
                                [], float('nan'), features,
                                [f"{self.messages['calibration']} {len(self.calibration)}/"
                                 f"{self.calibration_reps}"])
      self.results.append(result)
      return result
    if self.reference is not None:
      correct, errors, score = evaluate_personal(features, self.reference, self.rules)
    else:
      correct, errors, score = evaluate(features, self.rules)
    messages = ([self.messages['correct']] if correct
                else [self.messages[error] for error in errors if error in self.messages])
    result = RepetitionResult(len(self.results) + 1, repetition.start, repetition.end, correct,
                              errors, score, features, messages)
    self.results.append(result)
    return result

  def _live_warnings(self, frame):
    """Compensations visible right now, compared with the start of the movement.

    A warning shows only after it has held for a few frames, so single noisy
    frames do not flash messages.
    """
    if (self.calibrating or self.counter.state == self.counter.REST
        or self.counter._start is None):
      self._streak.clear()
      return []
    start = self.counter._start
    window = self._skeleton(start, frame)
    per_frame = frame_features(window, self.arm)
    first = slice(0, min(3, len(window.points)))
    checks = {}
    lean_limit, rise_limit = self.rules.max_trunk_lean, self.rules.max_elevation
    if self.reference is not None:
      lean_limit = self.reference['trunk_lean_change'] + self.rules.max_trunk_lean
      rise_limit = self.reference['shoulder_elevation'] + self.rules.max_elevation
    lean = abs(per_frame['trunk_incl'][-1] - np.nanmean(per_frame['trunk_incl'][first]))
    checks['trunk_lean'] = lean > lean_limit
    trunk = np.nanmean(per_frame['trunk_length'][first])
    rise = (per_frame['shoulder_height'][-1] - np.nanmean(per_frame['shoulder_height'][first])) / trunk
    checks['shoulder_elevation'] = rise > rise_limit
    elbow_limit = self.rules.min_elbow
    if self.reference is not None:
      elbow_limit = self.reference['elbow_min'] + self.rules.min_elbow
    # The elbow is only meaningful once the arm is away from the body.
    checks['elbow_flexion'] = (per_frame['theta'][-1] > 45
                               and per_frame['elbow'][-1] < elbow_limit)
    warnings = []
    for name, fired in checks.items():
      self._streak[name] = self._streak.get(name, 0) + 1 if fired else 0
      if self._streak[name] >= self.live_warning_frames:
        warnings.append(self.messages[name])
    return warnings

  def summary(self):
    """Counts and mean score of the set so far."""
    judged = [r for r in self.results if r.correct is not None]
    scores = [r.score for r in judged]
    errors = {}
    for result in judged:
      for error in result.errors:
        errors[error] = errors.get(error, 0) + 1
    return {'repetitions': len(self.results), 'calibration': len(self.results) - len(judged),
            'judged': len(judged), 'correct': sum(r.correct for r in judged),
            'mean_score': float(np.mean(scores)) if scores else float('nan'), 'errors': errors}


def _index(name):
  from datasets.common import INDEX
  return INDEX[name]


# --- drawing -----------------------------------------------------------------

_FONT_CANDIDATES = ('/System/Library/Fonts/Supplemental/Arial.ttf',
                    '/System/Library/Fonts/Helvetica.ttc',
                    'C:/Windows/Fonts/arial.ttf',
                    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
_font_cache = {}


def _font(size):
  if size not in _font_cache:
    from PIL import ImageFont
    font = None
    for path in _FONT_CANDIDATES:
      try:
        font = ImageFont.truetype(path, size)
        break
      except OSError:
        continue
    _font_cache[size] = font or ImageFont.load_default()
  return _font_cache[size]


def draw_feedback(rgb_image, feedback, session, last_result=None):
  """Return a copy of the RGB frame with count, angle/target and messages drawn on it.

  Everything sits in the bottom-left corner, stacked upwards (last result,
  count and angle, live warnings), so the joint angles the pose view writes
  at the top stay visible. Uses Pillow for the text so Turkish letters
  (ş, ğ, ı, ...) show correctly.
  """
  from PIL import Image, ImageDraw
  image = Image.fromarray(rgb_image)
  draw = ImageDraw.Draw(image)
  size = max(14, int(image.height / 22))
  font, small = _font(size), _font(int(size * 0.8))
  messages = session.messages
  margin = size // 2
  y = image.height

  def banner(text, text_font, colour, line_height):
    nonlocal y
    width = draw.textlength(text, font=text_font)
    y -= line_height
    draw.rectangle([0, y, width + 2 * margin, y + line_height], fill=colour)
    draw.text((margin, y + (line_height - text_font.size) // 2 if hasattr(text_font, 'size')
               else y + margin // 2), text, font=text_font, fill=(255, 255, 255))

  if last_result is not None:
    if last_result.correct is None:
      colour, text = (60, 60, 160), f"#{last_result.number}: " + ' · '.join(last_result.messages)
    else:
      colour = (30, 140, 60) if last_result.correct else (190, 40, 40)
      text = (f"#{last_result.number}: {last_result.score:.0f}/100 · "
              + ' · '.join(last_result.messages))
    banner(text, small, colour, int(size * 1.4))
  lines = [f"{messages['repetitions']}: {feedback.count}"]
  if math.isfinite(feedback.angle):
    target = (f" ({messages['target']} {feedback.target:.0f}°)"
              if math.isfinite(feedback.target) else '')
    lines.append(f"{messages['angle']}: {feedback.angle:.0f}°{target}")
  for line in reversed(lines):
    banner(line, font, (25, 25, 25), int(size * 1.3))
  for text in reversed(feedback.warnings):
    y -= margin // 2
    banner(text, small, (200, 120, 0), int(size * 1.2))
  return np.asarray(image)


RESULT_FIELDS = ('number', 'start_frame', 'end_frame', 'calibration', 'correct', 'score', 'errors',
                 'peak_angle', 'rom', 'duration_s', 'trunk_lean_change', 'shoulder_elevation',
                 'elbow_min')


def save_results(session, path):
  """Write one row per repetition of the set to a CSV file."""
  import csv
  with open(path, 'w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    writer.writerow(RESULT_FIELDS)
    for r in session.results:
      writer.writerow([r.number, r.start_frame, r.end_frame, int(r.correct is None),
                       '' if r.correct is None else int(r.correct),
                       '' if not math.isfinite(r.score) else r.score, ';'.join(r.errors)]
                      + [f"{r.features.get(key, float('nan')):.3f}" for key in RESULT_FIELDS[7:]])
