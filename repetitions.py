"""Find and count repetitions in a continuous shoulder-angle signal.

``RepetitionCounter`` takes one angle per frame (θ of the exercising arm, see
``features.frame_features``) and reports each repetition as soon as it ends,
so the same code works on a live camera stream and on a recorded video
(``segment_repetitions``).

A repetition starts when θ rises ``onset`` degrees above the resting angle
and ends when the arm is back near rest, or at the lowest point between two
repetitions when the arm goes up again without resting. Its start is moved
back to where the rise began (the last low point before the onset). Movements
smaller than ``min_rom`` or shorter than ``min_duration`` are ignored.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from filters import OneEuroFilter, butterworth


# One Euro settings for the counting signal. Much smoother than for drawing
# the skeleton: counting only needs the slow up-and-down, and the extra lag
# only delays the count by a fraction of a second. Chosen on REHAB24-6 Ex1
# (scripts/evaluate_repetitions.py), so check them again on the pilot data.
COUNTING_ONE_EURO = {'min_cutoff': 0.3, 'beta': 0.002}


# Counter settings per exercise. Extension only reaches about 40–60°, and an
# incomplete extension about half of that, so it needs lower thresholds.
COUNTER_SETTINGS = {'extension': {'onset': 8.0, 'min_rom': 12.0, 'rest_margin': 6.0}}


@dataclass(frozen=True)
class Repetition:
  start: int          # first frame (inclusive)
  end: int            # last frame (inclusive)
  peak_frame: int
  peak: float         # highest θ (degrees)
  baseline: float     # resting θ before the repetition (degrees)

  @property
  def rom(self):
    return self.peak - self.baseline

  def frames(self):
    return slice(self.start, self.end + 1)


class RepetitionCounter:
  """Streaming repetition detector. Call ``update(angle)`` once per frame.

  Parameters are in degrees and seconds:
    onset         rise above the resting angle that starts a repetition
    min_rom       smallest peak − rest for a movement to count
    drop          fraction of the amplitude θ must fall from the peak before
                  the repetition can end
    rest_margin   θ within this many degrees of rest counts as back at rest
    min_duration  shortest repetition that counts
    rest_window   how much resting signal the baseline is taken from
  """

  REST, RISING, FALLING = 'rest', 'rising', 'falling'

  def __init__(self, fps, onset=15.0, min_rom=30.0, drop=0.5, rest_margin=10.0,
               min_duration=0.5, rest_window=2.0):
    self.fps = float(fps)
    self.onset = onset
    self.min_rom = min_rom
    self.drop = drop
    self.rest_margin = rest_margin
    self.min_frames = int(round(min_duration * fps))
    self.rest_values = deque(maxlen=max(1, int(round(rest_window * fps))))
    self.frame = -1
    self.state = self.REST
    self.count = 0
    self.baseline = None
    self._low = None              # (frame, value) of the latest low point at rest
    self._start = None
    self._peak = None             # (frame, value)
    self._valley = None           # (frame, value) after the peak

  def _update_baseline(self, angle):
    self.rest_values.append(angle)
    self.baseline = float(np.percentile(self.rest_values, 20))

  def _finish(self, end):
    start, (peak_frame, peak) = self._start, self._peak
    repetition = Repetition(start, end, peak_frame, peak, self.baseline)
    self._start = self._peak = self._valley = None
    if peak - self.baseline >= self.min_rom and end - start + 1 >= self.min_frames:
      self.count += 1
      return repetition
    return None

  def update(self, angle):
    """Feed one frame's angle (NaN = not seen). Returns a finished Repetition or None."""
    self.frame += 1
    frame = self.frame
    if angle is None or not np.isfinite(angle):
      return None
    angle = float(angle)
    if self.baseline is None:
      self._update_baseline(angle)
      self._low = (frame, angle)
      return None

    if self.state == self.REST:
      if self._low is None or angle <= self._low[1] + 1.0:
        self._low = (frame, angle)
      if angle > self.baseline + self.onset:
        self.state = self.RISING
        self._start = self._low[0] if self._low else frame
        self._peak = (frame, angle)
      else:
        self._update_baseline(angle)
      return None

    if self.state == self.RISING:
      if angle > self._peak[1]:
        self._peak = (frame, angle)
      amplitude = self._peak[1] - self.baseline
      if angle < self._peak[1] - max(self.onset, self.drop * amplitude):
        self.state = self.FALLING
        self._valley = (frame, angle)
      return None

    # FALLING
    if angle < self._valley[1]:
      self._valley = (frame, angle)
    if angle <= self.baseline + self.rest_margin:
      repetition = self._finish(frame)
      self.state = self.REST
      self._low = (frame, angle)
      self.rest_values.clear()
      self._update_baseline(angle)
      return repetition
    if angle > self._valley[1] + self.onset:
      # Up again without resting: split at the lowest point in between.
      valley_frame = self._valley[0]
      repetition = self._finish(valley_frame)
      self.state = self.RISING
      self._start = valley_frame
      self._peak = (frame, angle)
      return repetition
    return None

  def flush(self):
    """End of the stream: close a repetition that is on its way down."""
    if self.state == self.FALLING and self._valley is not None:
      repetition = self._finish(self._valley[0])
      self.state = self.REST
      return repetition
    return None


class LiveRepetitionCounter(RepetitionCounter):
  """RepetitionCounter that smooths each incoming angle with a One Euro filter first."""

  def __init__(self, fps, filter_args=None, **counter_args):
    super().__init__(fps, **counter_args)
    self.filter = OneEuroFilter(fps, **(filter_args or COUNTING_ONE_EURO))

  def update(self, angle):
    if angle is None or not np.isfinite(angle):
      return super().update(float('nan'))
    return super().update(self.filter(float(angle)))


def segment_repetitions(angles, fps, smoothing='butterworth', cutoff_hz=3.0, **counter_args):
  """Find repetitions in a whole recorded angle series.

  ``smoothing`` is 'butterworth' (zero-phase, offline), 'one_euro' (as
  ``LiveRepetitionCounter`` does live) or None. Returns a list of Repetition.
  """
  angles = np.asarray(angles, dtype=float)
  if smoothing == 'butterworth':
    angles = butterworth(angles, fps, cutoff_hz)
  elif smoothing == 'one_euro':
    one_euro = OneEuroFilter(fps, **COUNTING_ONE_EURO)
    angles = np.array([one_euro(value) for value in angles])
  elif smoothing is not None:
    raise ValueError(f'unknown smoothing: {smoothing}')
  counter = RepetitionCounter(fps, **counter_args)
  found = [counter.update(value) for value in angles]
  found.append(counter.flush())
  return [repetition for repetition in found if repetition is not None]
