"""Rules vs. Random Forest on the same repetitions (proposal: ML comparison).

Uses the same groups, reference repetitions and test repetitions as
scripts/evaluate_personal.py, so the numbers are directly comparable:

  * Table 3 rules, thresholds tuned leave-one-person-out;
  * personal rules, starting tolerances (no tuning);
  * Random Forest on the features as measured;
  * Random Forest on the features relative to the person's reference.

The forests are trained leave-one-person-out as well. The report also lists
which features the forest relied on most (mean decrease in Gini impurity).
  .venv/bin/python scripts/evaluate_forest.py   # → out/forest_results.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_personal import GROUPS, load, split  # noqa: E402
from forest import leave_one_subject_out_forest  # noqa: E402
from personal import personal_rules  # noqa: E402
from scoring import Rules, evaluate, leave_one_subject_out, metrics  # noqa: E402

FEATURES = ('peak_angle', 'rom', 'duration_s', 'mean_omega', 'trunk_lean_change',
            'shoulder_elevation', 'elbow_min', 'plane_angle')
NAMES = {'peak_angle': 'tepe açı', 'rom': 'ROM', 'duration_s': 'süre', 'mean_omega': 'hız',
         'trunk_lean_change': 'gövde eğimi', 'shoulder_elevation': 'omuz yükselmesi',
         'elbow_min': 'dirsek', 'plane_angle': 'kol düzlemi'}


def matrix(rows, relative=False):
  source = [r['relative'] if relative else r for r in rows]
  return np.array([[row.get(key, np.nan) for key in FEATURES] for row in source], dtype=float)


def cell(m):
  return f"{m['accuracy']:.2f} (κ {m['kappa']:.2f})"


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--processed', default='data/processed')
  parser.add_argument('--reference', type=int, default=3)
  parser.add_argument('--trees', type=int, default=200)
  parser.add_argument('--report', default='out/forest_results.md')
  args = parser.parse_args(argv)
  cache = {}
  lines = ['# Kurallar ve Random Forest', '',
           'Aynı test tekrarları ve aynı kişisel referanslar (`out/personal_results.md`). Random '
           f'Forest: {args.trees} ağaç, derinlik ≤ 6, kişiye göre ayrılmış eğitim/test (LOSO). '
           'Özellikler: ' + ', '.join(NAMES[k] for k in FEATURES) + '. "Kişiye göre" = aynı '
           'özellikler kişinin referansından fark olarak (`personal.relative_features`); ROM ve '
           'hız olduğu gibi kaldı.', '',
           '| Grup | Test tekrarı | Table 3, LOSO | Kişisel kurallar | RF | RF, kişiye göre | '
           'RF\'nin en çok kullandığı (kişiye göre) |', '|---|---|---|---|---|---|---|']
  for dataset, title, exercise, keep in GROUPS:
    if dataset not in cache:
      cache[dataset] = load(dataset, Path(args.processed))
    test, _ = split([r for r in cache[dataset] if keep(r)], args.reference)
    labels = [r['correct'] for r in test]
    subjects = [r['subject'] for r in test]
    if len(set(subjects)) < 2 or len(set(labels)) < 2:
      continue
    fixed = Rules.for_exercise(exercise)
    rules_tuned, _ = leave_one_subject_out(test, labels, subjects, fixed)
    personal = [evaluate(r['relative'], personal_rules())[0] for r in test]
    forest, _ = leave_one_subject_out_forest(matrix(test), labels, subjects, n_trees=args.trees)
    forest_rel, importance = leave_one_subject_out_forest(matrix(test, True), labels, subjects,
                                                          n_trees=args.trees)
    top = ', '.join(NAMES[FEATURES[i]] for i in np.argsort(importance)[::-1][:3])
    cells = [cell(metrics(labels, p)) for p in (rules_tuned, personal, forest, forest_rel)]
    lines.append(f'| {title} | {len(test)} | ' + ' | '.join(cells) + f' | {top} |')
    print(f'{title}: ' + ' | '.join(cells) + f' | {top}')
  lines += ['', 'Hücreler: doğruluk (Cohen kappa); pozitif sınıf hatalı tekrar. Kurallar her hata '
            'için ayrı bir sebep söyler (geri bildirim mesajı buradan çıkar); Random Forest '
            'sadece doğru/hatalı der.']
  Path(args.report).parent.mkdir(parents=True, exist_ok=True)
  Path(args.report).write_text('\n'.join(lines) + '\n', encoding='utf-8')
  print(f'Report: {args.report}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
