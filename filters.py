"""Signal clean-up for landmark or angle series (proposal Table 2, pose estimation).

* ``interpolate_gaps``: fill short runs of missing values (frames where a
  landmark was not seen, or its visibility was below 0.5) linearly.
* ``butterworth``: zero-phase low-pass Butterworth filter for offline use
  (recorded videos); no time shift, but it needs the whole series.
* ``OneEuroFilter``: the adaptive low-pass filter of Casiez et al. (CHI 2012)
  for live use; it smooths strongly when the signal is slow and lets fast
  movements through with little lag.

Only NumPy is used, so no extra dependency is needed.
"""
import math

import numpy as np


def interpolate_gaps(values, max_gap=None):
  """Linearly fill NaN runs inside the series that are at most ``max_gap`` long.

  Leading and trailing NaN runs are left as they are (there is nothing to
  interpolate from). ``max_gap=None`` fills every inner gap.
  """
  values = np.asarray(values, dtype=float).copy()
  finite = np.flatnonzero(np.isfinite(values))
  if len(finite) < 2:
    return values
  index = np.arange(len(values))
  filled = np.interp(index, finite, values[finite])
  missing = ~np.isfinite(values)
  missing[:finite[0]] = False
  missing[finite[-1] + 1:] = False
  if max_gap is not None:
    # Keep the gaps longer than max_gap missing.
    starts = np.flatnonzero(missing & ~np.r_[False, missing[:-1]])
    for start in starts:
      end = start
      while end < len(values) and missing[end]:
        end += 1
      if end - start > max_gap:
        missing[start:end] = False
  values[missing] = filled[missing]
  return values


def _butterworth_coefficients(cutoff_hz, fps):
  """Second-order low-pass Butterworth biquad (bilinear transform)."""
  if not 0 < cutoff_hz < fps / 2:
    raise ValueError(f'cutoff must be between 0 and {fps / 2} Hz')
  k = math.tan(math.pi * cutoff_hz / fps)
  norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
  b0 = k * k * norm
  return (b0, 2 * b0, b0), (2 * (k * k - 1) * norm, (1 - math.sqrt(2.0) * k + k * k) * norm)


def _biquad(values, b, a):
  out = np.empty_like(values)
  x1 = x2 = y1 = y2 = values[0]        # start in steady state at the first value
  for i, x in enumerate(values):
    y = b[0] * x + b[1] * x1 + b[2] * x2 - a[0] * y1 - a[1] * y2
    x2, x1, y2, y1 = x1, x, y1, y
    out[i] = y
  return out


def butterworth(values, fps, cutoff_hz=3.0):
  """Zero-phase (forward and backward) 2nd-order low-pass Butterworth filter.

  Missing values are interpolated for filtering and put back afterwards.
  The effective order is 4 because the filter runs twice.
  """
  values = np.asarray(values, dtype=float)
  missing = ~np.isfinite(values)
  if missing.all() or len(values) < 3:
    return values.copy()
  filled = interpolate_gaps(values)
  finite = np.flatnonzero(np.isfinite(filled))
  filled[:finite[0]] = filled[finite[0]]
  filled[finite[-1] + 1:] = filled[finite[-1]]
  b, a = _butterworth_coefficients(cutoff_hz, fps)
  pad = min(len(filled) - 1, int(3 * fps / cutoff_hz))
  # Odd reflection at both ends reduces start-up transients.
  padded = np.r_[2 * filled[0] - filled[pad:0:-1], filled,
                 2 * filled[-1] - filled[-2:-pad - 2:-1]]
  smoothed = _biquad(_biquad(padded, b, a)[::-1], b, a)[::-1]
  result = smoothed[pad:pad + len(filled)]
  result[missing] = np.nan
  return result


class OneEuroFilter:
  """One Euro filter for a stream of scalars or arrays (e.g. 33×3 landmarks).

  ``min_cutoff`` (Hz) sets smoothing at rest, ``beta`` how quickly the cutoff
  rises with speed. Missing values (NaN) are passed through and do not update
  the state, so one lost frame does not disturb the filter.
  """

  def __init__(self, fps, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
    self.fps = float(fps)
    self.min_cutoff = min_cutoff
    self.beta = beta
    self.d_cutoff = d_cutoff
    self.value = None
    self.derivative = None

  def _alpha(self, cutoff):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau * self.fps)

  def reset(self):
    self.value = None
    self.derivative = None

  def __call__(self, value):
    value = np.asarray(value, dtype=float)
    if self.value is None:
      self.value = value.copy()
      self.derivative = np.zeros_like(value)
      return self.value.copy()
    ok = np.isfinite(value) & np.isfinite(self.value)
    derivative = np.where(ok, (value - self.value) * self.fps, 0.0)
    a_d = self._alpha(self.d_cutoff)
    self.derivative = np.where(ok, a_d * derivative + (1 - a_d) * self.derivative,
                               self.derivative)
    cutoff = self.min_cutoff + self.beta * np.abs(self.derivative)
    tau = 1.0 / (2 * math.pi * cutoff)
    alpha = 1.0 / (1.0 + tau * self.fps)
    smoothed = alpha * value + (1 - alpha) * self.value
    # Where the previous state was missing, start again from the new value.
    restart = np.isfinite(value) & ~np.isfinite(self.value)
    self.value = np.where(ok, smoothed, np.where(restart, value, self.value))
    result = np.where(np.isfinite(value), self.value, np.nan)
    return result if result.shape else float(result)
