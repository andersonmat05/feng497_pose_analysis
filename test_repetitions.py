import math
import unittest

import numpy as np

from filters import OneEuroFilter, butterworth, interpolate_gaps
from repetitions import LiveRepetitionCounter, RepetitionCounter, segment_repetitions

FPS = 30


def bump(peak, seconds, rest=20.0):
  """One repetition: rest → peak → rest following half a sine wave."""
  n = int(seconds * FPS)
  return rest + (peak - rest) * np.sin(np.linspace(0, math.pi, n))


def signal(parts, noise=0.0, seed=0):
  values = np.concatenate(parts)
  return values + np.random.default_rng(seed).normal(0, noise, len(values))


def rest(seconds, value=20.0):
  return np.full(int(seconds * FPS), value)


class FilterTests(unittest.TestCase):
  def test_interpolate_short_gaps_only(self):
    values = np.array([0.0, np.nan, 2.0, np.nan, np.nan, np.nan, 6.0, np.nan])
    np.testing.assert_allclose(interpolate_gaps(values, max_gap=1)[:3], [0, 1, 2])
    self.assertTrue(np.isnan(interpolate_gaps(values, max_gap=1)[3:6]).all())
    np.testing.assert_allclose(interpolate_gaps(values)[:7], [0, 1, 2, 3, 4, 5, 6])
    self.assertTrue(np.isnan(interpolate_gaps(values)[7]))

  def test_butterworth_keeps_slow_movement_and_removes_jitter(self):
    t = np.arange(10 * FPS) / FPS
    slow = 60 * np.sin(2 * math.pi * 0.25 * t)
    jitter = 5 * np.sin(2 * math.pi * 12 * t)
    smoothed = butterworth(slow + jitter, FPS, cutoff_hz=3.0)
    inner = slice(FPS, -FPS)
    self.assertLess(np.max(np.abs(smoothed[inner] - slow[inner])), 1.0)
    # Zero phase: the peak stays where it was.
    self.assertEqual(int(np.argmax(smoothed[:4 * FPS])), int(np.argmax(slow[:4 * FPS])))

  def test_butterworth_keeps_missing_frames_missing(self):
    values = bump(150, 4)
    values[30:33] = np.nan
    smoothed = butterworth(values, FPS)
    self.assertTrue(np.isnan(smoothed[30:33]).all())
    self.assertTrue(np.isfinite(smoothed[33:]).all())

  def test_one_euro_settles_and_skips_missing_values(self):
    one_euro = OneEuroFilter(FPS)
    outputs = [one_euro(v) for v in [10.0] * 5 + [float('nan')] + [20.0] * 120]
    self.assertTrue(math.isnan(outputs[5]))
    self.assertAlmostEqual(outputs[-1], 20.0, places=2)
    self.assertLess(outputs[6], 20.0)                         # smoothed, not a jump
    points = OneEuroFilter(FPS)(np.ones((33, 3)))
    self.assertEqual(points.shape, (33, 3))


class RepetitionCounterTests(unittest.TestCase):
  def test_separate_repetitions_are_counted_with_their_bounds(self):
    parts = [rest(2)]
    starts = []
    for peak in (150, 140, 120):
      starts.append(sum(len(p) for p in parts))
      parts += [bump(peak, 3), rest(1.5)]
    found = segment_repetitions(signal(parts, noise=1.5), FPS)
    self.assertEqual(len(found), 3)
    for repetition, start, peak in zip(found, starts, (150, 140, 120)):
      self.assertLess(abs(repetition.start - start), 0.3 * FPS)
      self.assertLess(abs(repetition.end - (start + 3 * FPS)), 0.4 * FPS)
      self.assertAlmostEqual(repetition.peak, peak, delta=4)
      self.assertAlmostEqual(repetition.baseline, 20, delta=3)

  def test_back_to_back_repetitions_split_at_the_valley(self):
    # The arm only comes down to 50° between repetitions.
    down_up = np.r_[np.linspace(150, 50, 45), np.linspace(50, 150, 45)]
    values = np.r_[rest(1), np.linspace(20, 150, 45), down_up, down_up,
                   np.linspace(150, 20, 45), rest(1)]
    found = segment_repetitions(signal([values], noise=1.0), FPS)
    self.assertEqual(len(found), 3)
    self.assertLess(abs(found[0].end - (FPS + 90)), 6)
    self.assertEqual(found[1].start, found[0].end)

  def test_small_movements_and_incomplete_range_are_handled(self):
    values = signal([rest(1), bump(35, 1.5), rest(1), bump(80, 3), rest(1)], noise=1.0)
    found = segment_repetitions(values, FPS)
    self.assertEqual(len(found), 1)                 # the 15° wiggle is ignored
    self.assertAlmostEqual(found[0].peak, 80, delta=4)  # a half-range rep still counts

  def test_streaming_reports_each_repetition_after_it_ends(self):
    values = signal([rest(1), bump(150, 3), rest(2), bump(150, 3), rest(1)], noise=1.0)
    counter = RepetitionCounter(FPS)
    reported = [(frame, rep) for frame, value in enumerate(values)
                if (rep := counter.update(value)) is not None]
    self.assertEqual(counter.count, 2)
    first_frame, first = reported[0]
    self.assertLess(first_frame - first.end, 2)      # reported right when it ends

  def test_live_counter_filters_jitter(self):
    values = signal([rest(1), bump(150, 3), rest(2), bump(140, 3), rest(1)], noise=6.0)
    counter = LiveRepetitionCounter(FPS)
    found = [rep for value in values if (rep := counter.update(value)) is not None]
    self.assertEqual(len(found), 2)
    self.assertEqual(counter.update(float('nan')), None)

  def test_missing_frames_do_not_break_counting(self):
    values = signal([rest(1), bump(150, 3), rest(1)], noise=1.0)
    values[50:60] = np.nan
    self.assertEqual(len(segment_repetitions(values, FPS)), 1)
    self.assertEqual(len(segment_repetitions(values, FPS, smoothing='one_euro')), 1)


if __name__ == '__main__':
  unittest.main()
