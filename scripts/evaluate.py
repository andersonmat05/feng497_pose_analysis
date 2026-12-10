"""Rule-based correct/incorrect evaluation on converted public datasets.

Usage:
  .venv/bin/python scripts/evaluate.py --dataset ui_prmd   # → out/ui_prmd_results.md
  .venv/bin/python scripts/evaluate.py --dataset irds      # → out/irds_results.md
  add --plane-rule to also tune the optional plane-of-elevation rule (not in Table 3)

For each exercise group: (a) the proposal's initial thresholds unchanged and
(b) thresholds tuned with leave-one-subject-out. Per-repetition features are
written next to the dataset's index.csv as features.csv.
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
from scoring import (PLANE_SEARCH_SPACE, Rules, active_errors, evaluate,  # noqa: E402
                     leave_one_subject_out, metrics)

FEATURE_KEYS = ('peak_angle', 'rom', 'duration_s', 'mean_omega', 'trunk_lean_change',
                'shoulder_elevation', 'elbow_min', 'plane_angle')
RULE_NAMES = ('target_peak', 'max_trunk_lean', 'max_elevation', 'min_elbow', 'min_duration')

# Each group: (title, exercise for the rules, row filter).
DATASETS = {
    'ui_prmd': {
        'title': 'UI-PRMD (Kinect v2, 10 sağlıklı denek)',
        # m10 scaption is not in the proposal; scored with the abduction rules as an extra.
        # m09 (rotation, optional E4) needs an angle Table 3 does not define.
        'groups': [
            ('m07 abdüksiyon', 'abduction', lambda r: r['movement'] == '7'),
            ('m08 ekstansiyon', 'extension', lambda r: r['movement'] == '8'),
            ('m10 skapsiyon (ek)', 'abduction', lambda r: r['movement'] == '10'),
        ],
    },
    'irds': {
        'title': 'IRDS (Kinect One, ayakta kayıtlar)',
        # Almost every incorrect repetition is a patient's, so "all subjects" partly
        # measures healthy vs patient. The patient-only rows are the fairer test.
        'groups': [
            ('Omuz fleksiyonu (2, 3), tüm denekler', 'flexion',
             lambda r: r['movement'] in ('2', '3')),
            ('Omuz fleksiyonu (2, 3), sadece hastalar', 'flexion',
             lambda r: r['movement'] in ('2', '3') and r['group'] == 'patient'),
            ('Omuz abdüksiyonu (4, 5), tüm denekler', 'abduction',
             lambda r: r['movement'] in ('4', '5')),
            ('Omuz abdüksiyonu (4, 5), sadece hastalar', 'abduction',
             lambda r: r['movement'] in ('4', '5') and r['group'] == 'patient'),
        ],
    },
}


def fmt(value, digits=2):
  if value in (float('inf'), float('-inf')):
    return 'kapalı'
  return f'{value:.{digits}f}'


def compute_features(index_rows, exercise_of):
  rows = []
  for row in index_rows:
    if row.get('arm') not in ('left', 'right'):
      continue      # bilateral or unknown arm
    skeleton = load_landmark_csv(row['csv'], fps=float(row['fps']))
    feats = repetition_features(skeleton, row['arm'], exercise_of(row))
    rows.append({**{k: row[k] for k in ('movement', 'subject', 'episode', 'arm')},
                 'group': row.get('group', 'healthy'),
                 'correct': row['label'] == 'correct', **feats})
  return rows


def report_group(title, exercise, subset, plane_rule=False):
  labels = [r['correct'] for r in subset]
  subjects = [r['subject'] for r in subset]
  start = Rules.for_exercise(exercise)
  default_metrics = metrics(labels, [evaluate(r, start)[0] for r in subset])
  tuned_predictions, fold_rules = leave_one_subject_out(
      subset, labels, subjects, start, search_space=PLANE_SEARCH_SPACE if plane_rule else None)
  tuned_metrics = metrics(labels, tuned_predictions)
  n_ok, n_bad = sum(labels), len(labels) - sum(labels)
  lines = [f'## {title}', '',
           f'{len(subset)} tekrar ({n_ok} doğru, {n_bad} hatalı), '
           f'{len(set(subjects))} denek.', '',
           '| | Doğruluk | Dengeli doğ. | Kesinlik | Duyarlılık | F1 | Kappa | TP/FN/FP/TN |',
           '|---|---|---|---|---|---|---|---|']
  for name, m in (('Proposal eşikleri', default_metrics), ('LOSO ayarlı', tuned_metrics)):
    lines.append(f"| {name} | {m['accuracy']:.2f} | {m['balanced_accuracy']:.2f} | "
                 f"{m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} | "
                 f"{m['kappa']:.2f} | {m['tp']}/{m['fn']}/{m['fp']}/{m['tn']} |")
  lines += ['', 'Proposal eşikleriyle hangi kural ne sıklıkla tetiklendi (doğru / hatalı tekrarlarda):', '']
  for name, fires in active_errors(start):
    ok = [fires(r, start) for r in subset if r['correct']]
    bad = [fires(r, start) for r in subset if not r['correct']]
    lines.append(f'- `{name}`: %{100 * np.mean(ok) if ok else float("nan"):.0f} / '
                 f'%{100 * np.mean(bad) if bad else float("nan"):.0f}')
  lines += ['', 'Özellik medyanları (doğru / hatalı):', '']
  for key in FEATURE_KEYS:
    ok = [r[key] for r in subset if r['correct']]
    bad = [r[key] for r in subset if not r['correct']]
    lines.append(f'- {key}: {fmt(statistics.median(ok)) if ok else "-"} / '
                 f'{fmt(statistics.median(bad)) if bad else "-"}')
  lines += ['', 'LOSO katlarında seçilen eşikler (medyan; "kapalı" = kural kullanılmadı):', '']
  for name in RULE_NAMES + (('max_plane_deviation',) if plane_rule else ()):
    values = [getattr(rules, name) for rules in fold_rules.values()]
    finite = [v for v in values if np.isfinite(v)]
    text = fmt(statistics.median(finite)) if finite else 'kapalı'
    lines.append(f'- {name}: {text} (başlangıç {fmt(getattr(start, name))}; '
                 f'{len(values) - len(finite)}/{len(values)} katta kapalı)')
  lines.append('')
  return lines, default_metrics, tuned_metrics


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--dataset', choices=sorted(DATASETS), default='ui_prmd')
  parser.add_argument('--index', help='Defaults to data/processed/<dataset>/index.csv')
  parser.add_argument('--report', help='Defaults to out/<dataset>_results.md')
  parser.add_argument('--plane-rule', action='store_true',
                      help='Also tune the plane-of-elevation rule (not in Table 3)')
  args = parser.parse_args(argv)
  config = DATASETS[args.dataset]
  index_path = Path(args.index or f'data/processed/{args.dataset}/index.csv')
  report_path = Path(args.report or f'out/{args.dataset}_results.md')

  with open(index_path, newline='') as file:
    index_rows = list(csv.DictReader(file))
  exercise_by_filter = config['groups']

  def exercise_of(row):
    return next((exercise for _, exercise, keep in exercise_by_filter if keep(row)), None)

  wanted = [row for row in index_rows if exercise_of(row)]
  rows = compute_features(wanted, exercise_of)
  with open(index_path.with_name('features.csv'), 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

  lines = [f'# {config["title"]}: kural tabanlı değerlendirme', '',
           'Pozitif sınıf = hatalı tekrar (sistem hatayı yakaladı mı). Eşik ayarı deneğe '
           'göre ayrılmış (leave-one-subject-out): bir denek ayarda hiç kullanılmadan test edilir.', '']
  for title, exercise, keep in config['groups']:
    subset = [r for r in rows if keep({**r, 'movement': str(r['movement'])})]
    if not subset:
      continue
    group_lines, default_metrics, tuned_metrics = report_group(title, exercise, subset,
                                                               args.plane_rule)
    lines += group_lines
    print(f"{title}: proposal acc {default_metrics['accuracy']:.2f} | LOSO acc "
          f"{tuned_metrics['accuracy']:.2f} bal {tuned_metrics['balanced_accuracy']:.2f} "
          f"F1 {tuned_metrics['f1']:.2f} kappa {tuned_metrics['kappa']:.2f}")
  report_path.parent.mkdir(parents=True, exist_ok=True)
  report_path.write_text('\n'.join(lines), encoding='utf-8')
  print(f'Report: {report_path}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
