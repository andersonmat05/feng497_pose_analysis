"""Agreement statistics for comparing an estimated angle with a reference.

Used to compare MediaPipe angles with mocap (REHAB24-6) and, later, with
goniometer readings in the pilot study.
"""
import math

import numpy as np


def agreement(reference, estimate):
  """Error statistics of ``estimate - reference``, ignoring missing values.

  Returns n, MAE, RMSE, bias (mean difference), SD of the difference,
  Bland–Altman 95% limits of agreement (bias ± 1.96 SD) and Pearson r,
  or None when fewer than three pairs are available.
  """
  reference = np.asarray(reference, dtype=float)
  estimate = np.asarray(estimate, dtype=float)
  ok = np.isfinite(reference) & np.isfinite(estimate)
  diff = estimate[ok] - reference[ok]
  if len(diff) < 3:
    return None
  bias, sd = float(np.mean(diff)), float(np.std(diff, ddof=1))
  spread = np.std(reference[ok]) * np.std(estimate[ok])
  r = float(np.corrcoef(reference[ok], estimate[ok])[0, 1]) if spread > 0 else float('nan')
  return {'n': int(len(diff)), 'mae': float(np.mean(np.abs(diff))),
          'rmse': float(np.sqrt(np.mean(diff ** 2))), 'bias': bias, 'sd': sd,
          'loa_low': bias - 1.96 * sd, 'loa_high': bias + 1.96 * sd, 'r': r}


def best_lag(reference, estimate, max_lag=15, min_pairs=30):
  """Return (lag, r): the shift where ``estimate[t + lag]`` best correlates with ``reference[t]``.

  A positive lag means the estimate runs behind the reference. Missing values
  are skipped; r is NaN when no shift has ``min_pairs`` usable pairs.
  """
  reference = np.asarray(reference, dtype=float)
  estimate = np.asarray(estimate, dtype=float)
  best_lag_value, best_r = 0, float('nan')
  for lag in range(-max_lag, max_lag + 1):
    if lag >= 0:
      a, b = reference[:len(reference) - lag], estimate[lag:]
    else:
      a, b = reference[-lag:], estimate[:len(estimate) + lag]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_pairs or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
      continue
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    if not math.isfinite(best_r) or r > best_r:
      best_lag_value, best_r = lag, r
  return best_lag_value, best_r
