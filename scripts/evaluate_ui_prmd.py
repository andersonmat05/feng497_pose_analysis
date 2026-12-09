"""Rule-based correct/incorrect evaluation on UI-PRMD (Kinect, converted CSVs).

Usage:
  .venv/bin/python scripts/evaluate_ui_prmd.py [--index data/processed/ui_prmd/index.csv]
      [--report out/ui_prmd_results.md]

For each exercise: (a) the proposal's initial thresholds unchanged, (b) thresholds
tuned with leave-one-subject-out. Also writes per-repetition features to
data/processed/ui_prmd/features.csv.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.common import load_landmark_csv  # noqa: E402
from features import repetition_features  # noqa: E402
from scoring import ERRORS, Rules, evaluate, leave_one_subject_out, metrics  # noqa: E402

# UI-PRMD movement → proposal exercise. m10 scaption is not in the proposal;
# it is scored with the abduction rules as an extra. m09 (rotation, optional
# E4) needs a forearm-rotation angle that Table 3 does not define yet.
EXERCISES = {7: 'abduction', 8: 'extension', 10: 'abduction'}
NAMES = {7: 'm07 abdüksiyon', 8: 'm08 ekstansiyon', 10: 'm10 skapsiyon (ek)'}
FEATURE_KEYS = ('peak_angle', 'rom', 'duration_s', 'mean_omega', 'trunk_lean_change',
                'shoulder_elevation', 'elbow_min')


def fmt(value, digits=2):
  if value in (float('inf'), float('-inf')):
    return 'kapalı'
  return f'{value:.{digits}f}'


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--index', default='data/processed/ui_prmd/index.csv')
  parser.add_argument('--report', default='out/ui_prmd_results.md')
  args = parser.parse_args(argv)

  with open(args.index, newline='') as file:
    index = [row for row in csv.DictReader(file) if int(row['movement']) in EXERCISES]

  rows = []
  for row in index:
    movement = int(row['movement'])
    skeleton = load_landmark_csv(row['csv'], fps=float(row['fps']))
    feats = repetition_features(skeleton, row['arm'], EXERCISES[movement])
    rows.append({'movement': movement, 'subject': int(row['subject']),
                 'episode': int(row['episode']), 'arm': row['arm'],
                 'correct': row['label'] == 'correct', **feats})

  features_path = Path(args.index).with_name('features.csv')
  with open(features_path, 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

  lines = ['# UI-PRMD: kural tabanlı değerlendirme (Kinect)', '',
           'Pozitif sınıf = hatalı tekrar (sistem hatayı yakaladı mı). '
           'Eşik ayarı deneğe göre ayrılmış (leave-one-subject-out, 10 denek).', '']
  summary = []
  for movement, exercise in EXERCISES.items():
    subset = [r for r in rows if r['movement'] == movement]
    labels = [r['correct'] for r in subset]
    subjects = [r['subject'] for r in subset]
    start = Rules.for_exercise(exercise)

    default_predictions = [evaluate(r, start)[0] for r in subset]
    default_metrics = metrics(labels, default_predictions)
    tuned_predictions, fold_rules = leave_one_subject_out(subset, labels, subjects, start)
    tuned_metrics = metrics(labels, tuned_predictions)
    summary.append((NAMES[movement], default_metrics, tuned_metrics))

    lines += [f'## {NAMES[movement]} ({len(subset)} tekrar)', '',
              '| | Doğruluk | Dengeli doğ. | Kesinlik | Duyarlılık | F1 | Kappa | TP/FN/FP/TN |',
              '|---|---|---|---|---|---|---|---|']
    for title, m in (('Proposal eşikleri', default_metrics), ('LOSO ayarlı', tuned_metrics)):
      lines.append(f"| {title} | {m['accuracy']:.2f} | {m['balanced_accuracy']:.2f} | "
                   f"{m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} | "
                   f"{m['kappa']:.2f} | {m['tp']}/{m['fn']}/{m['fp']}/{m['tn']} |")
    lines += ['', 'Proposal eşikleriyle hangi kural ne sıklıkla tetiklendi (doğru / hatalı tekrarlarda):', '']
    for name, fires in ERRORS:
      ok_rate = np.mean([fires(r, start) for r in subset if r['correct']])
      bad_rate = np.mean([fires(r, start) for r in subset if not r['correct']])
      lines.append(f'- `{name}`: %{100 * ok_rate:.0f} / %{100 * bad_rate:.0f}')
    lines += ['', 'Özellik medyanları (doğru / hatalı):', '']
    for key in FEATURE_KEYS:
      ok = statistics.median(r[key] for r in subset if r['correct'])
      bad = statistics.median(r[key] for r in subset if not r['correct'])
      lines.append(f'- {key}: {fmt(ok)} / {fmt(bad)}')
    lines += ['', 'LOSO katlarında seçilen eşikler (medyan; "kapalı" = kural kullanılmadı):', '']
    for name in ('target_peak', 'max_trunk_lean', 'max_elevation', 'min_elbow', 'min_duration'):
      values = [getattr(rules, name) for rules in fold_rules.values()]
      finite = [v for v in values if np.isfinite(v)]
      off = len(values) - len(finite)
      text = fmt(statistics.median(finite)) if finite else 'kapalı'
      lines.append(f'- {name}: {text} (başlangıç {fmt(getattr(start, name))}; '
                   f'{off}/{len(values)} katta kapalı)')
    lines.append('')

  Path(args.report).parent.mkdir(parents=True, exist_ok=True)
  Path(args.report).write_text('\n'.join(lines), encoding='utf-8')
  for name, d, t in summary:
    print(f"{name}: proposal acc {d['accuracy']:.2f} F1 {d['f1']:.2f} | "
          f"LOSO acc {t['accuracy']:.2f} bal {t['balanced_accuracy']:.2f} F1 {t['f1']:.2f} "
          f"kappa {t['kappa']:.2f}")
  print(f'Report: {args.report}\nFeatures: {features_path}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
