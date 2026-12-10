"""Fixed (Table 3) thresholds vs. a per-person reference, on all three datasets.

For every person the first ``--reference`` correct repetitions (in recording
order) play the role of the supervised calibration: they set the person's
reference and are left out of the test. All other repetitions of that person
are judged four ways, on exactly the same test repetitions:

  1. Table 3 thresholds, unchanged;
  2. Table 3 rules with thresholds tuned leave-one-person-out;
  3. personal rules (``personal.py``) with the starting tolerances;
  4. personal rules with tolerances tuned leave-one-person-out.

People with fewer correct repetitions than needed for the reference are left
out (e.g. IRDS patients who never did a correct repetition); the report says
how many.

Needs data/processed/{ui_prmd,irds}/features.csv (scripts/evaluate.py) and
data/processed/rehab24_6/repetitions.csv (scripts/compare_rehab24_6.py).
  .venv/bin/python scripts/evaluate_personal.py   # → out/personal_results.md
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from personal import (PERSONAL_SEARCH_SPACE, personal_rules, reference_from,  # noqa: E402
                      relative_features)
from scoring import Rules, evaluate, leave_one_subject_out, metrics  # noqa: E402

NUMERIC = ('peak_angle', 'neutral_angle', 'rom', 'duration_s', 'mean_omega',
           'trunk_lean_change', 'shoulder_elevation', 'elbow_min', 'plane_angle')

# (dataset, title, exercise, row filter)
GROUPS = (
    ('ui_prmd', 'UI-PRMD m07 abdüksiyon', 'abduction', lambda r: r['movement'] == '7'),
    ('ui_prmd', 'UI-PRMD m08 ekstansiyon', 'extension', lambda r: r['movement'] == '8'),
    ('ui_prmd', 'UI-PRMD m10 skapsiyon (ek)', 'abduction', lambda r: r['movement'] == '10'),
    ('irds', 'IRDS fleksiyon, tüm denekler', 'flexion', lambda r: r['movement'] in ('2', '3')),
    ('irds', 'IRDS fleksiyon, sadece hastalar', 'flexion',
     lambda r: r['movement'] in ('2', '3') and r['group'] == 'patient'),
    ('irds', 'IRDS abdüksiyon, tüm denekler', 'abduction', lambda r: r['movement'] in ('4', '5')),
    ('irds', 'IRDS abdüksiyon, sadece hastalar', 'abduction',
     lambda r: r['movement'] in ('4', '5') and r['group'] == 'patient'),
    ('rehab24_6', 'REHAB24-6 Ex1, mocap', 'abduction', lambda r: r['source'] == 'mocap'),
    ('rehab24_6', 'REHAB24-6 Ex1, MediaPipe 2D önden (Cam17)', 'abduction',
     lambda r: r['source'] == '2d' and r['camera'] == 'Camera17'),
    ('rehab24_6', 'REHAB24-6 Ex1, MediaPipe 3D önden (Cam17)', 'abduction',
     lambda r: r['source'] == '3d' and r['camera'] == 'Camera17'),
)


def load(dataset, processed):
  """Rows with a 'subject', an 'order' and float features."""
  if dataset == 'rehab24_6':
    path = processed / 'rehab24_6' / 'repetitions.csv'
  else:
    path = processed / dataset / 'features.csv'
  with open(path, newline='') as file:
    rows = list(csv.DictReader(file))
  for row in rows:
    for key in NUMERIC:
      value = row.get(key, '')
      row[key] = float(value) if value not in ('', None) else float('nan')
    row['correct'] = row['correct'] == 'True'
    if dataset == 'rehab24_6':
      row['subject'] = row['person']
      row['order'] = (row['video'], int(row['repetition']))
    else:
      row['order'] = (row['movement'], int(row['episode']))
  return rows


def split(rows, count):
  """Per person (and arm): first ``count`` correct reps → reference; the rest → test."""
  test, skipped = [], set()
  people = {}
  for row in rows:
    people.setdefault((row['subject'], row.get('arm')), []).append(row)
  for key, person_rows in people.items():
    person_rows.sort(key=lambda r: r['order'])
    correct = [r for r in person_rows if r['correct']]
    if len(correct) < count:
      skipped.add(key[0])
      continue
    reference_rows = correct[:count]
    reference = reference_from(reference_rows)
    for row in person_rows:
      if any(row is r for r in reference_rows):
        continue
      test.append({**row, 'relative': relative_features(row, reference)})
  return test, skipped


def compare(test, exercise):
  labels = [r['correct'] for r in test]
  subjects = [r['subject'] for r in test]
  fixed = Rules.for_exercise(exercise)
  results = {'fixed': metrics(labels, [evaluate(r, fixed)[0] for r in test])}
  predictions, _ = leave_one_subject_out(test, labels, subjects, fixed)
  results['fixed_tuned'] = metrics(labels, predictions)
  relative = [r['relative'] for r in test]
  start = personal_rules()
  results['personal'] = metrics(labels, [evaluate(r, start)[0] for r in relative])
  predictions, folds = leave_one_subject_out(relative, labels, subjects, start,
                                             search_space=PERSONAL_SEARCH_SPACE)
  results['personal_tuned'] = metrics(labels, predictions)
  return results, folds


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--processed', default='data/processed')
  parser.add_argument('--reference', type=int, default=3,
                      help='Correct repetitions per person used as the reference (default 3)')
  parser.add_argument('--report', default='out/personal_results.md')
  args = parser.parse_args(argv)
  processed = Path(args.processed)
  cache = {}
  lines = ['# Sabit eşikler ve kişisel referans', '',
           f'Her kişinin kayıt sırasındaki ilk {args.reference} doğru tekrarı "kalibrasyon" '
           'sayıldı (terapist gözetiminde yapılan örnek tekrarlar gibi): kişinin referansı '
           'bunlardan çıkarıldı ve bu tekrarlar teste girmedi. Dört yöntem aynı test '
           'tekrarlarında karşılaştırıldı. "LOSO" = eşikler/toleranslar diğer kişilerde ayarlandı, '
           'test edilen kişi ayarda hiç kullanılmadı.', '',
           'Kişisel kurallar (`personal.py`): tepe açısı referansın en fazla 15° altında, gövde '
           'eğimi referanstan en fazla 8° fazla, omuz yükselmesi referanstan en fazla gövde '
           'boyunun %5\'i fazla, dirsek referanstan en fazla 20° daha bükük, süre referansın en az '
           'yarısı. Başlangıç toleransları seçim; Table 3 varsayılanları değişmedi.', '',
           '| Grup | Test tekrarı (doğru/hatalı) | Kişi (dışarıda kalan) | 1. Table 3 | '
           '2. Table 3, LOSO | 3. Kişisel | 4. Kişisel, LOSO |', '|---|---|---|---|---|---|---|']
  tuned_lines = ['', '## LOSO\'da seçilen kişisel toleranslar (medyan)', '',
                 '| Grup | Tepe (°) | Gövde (°) | Omuz | Dirsek (°) | Süre oranı |',
                 '|---|---|---|---|---|---|']
  for dataset, title, exercise, keep in GROUPS:
    if dataset not in cache:
      cache[dataset] = load(dataset, processed)
    rows = [r for r in cache[dataset] if keep(r)]
    test, skipped = split(rows, args.reference)
    if len({r['subject'] for r in test}) < 2 or len({r['correct'] for r in test}) < 2:
      lines.append(f'| {title} | yetersiz | | | | | |')
      continue
    results, folds = compare(test, exercise)
    n_ok = sum(r['correct'] for r in test)
    cells = [f"{results[k]['accuracy']:.2f} (κ {results[k]['kappa']:.2f})"
             for k in ('fixed', 'fixed_tuned', 'personal', 'personal_tuned')]
    lines.append(f'| {title} | {len(test)} ({n_ok}/{len(test) - n_ok}) | '
                 f'{len({r["subject"] for r in test})} ({len(skipped)}) | ' + ' | '.join(cells) + ' |')
    print(f'{title}: ' + ' | '.join(cells))

    def median_of(name):
      values = sorted(getattr(rules, name) for rules in folds.values())
      finite = [v for v in values if abs(v) != float('inf')]
      if len(finite) <= len(values) // 2:
        return 'kapalı'
      return f'{values[len(values) // 2]:.2f}'.replace('inf', 'kapalı')
    tuned_lines.append(f'| {title} | ' + ' | '.join(
        median_of(n) for n in ('target_peak', 'max_trunk_lean', 'max_elevation', 'min_elbow',
                               'min_duration')) + ' |')
  lines += ['', 'Hücreler: doğruluk (Cohen kappa). Pozitif sınıf hatalı tekrar. Sınıflar dengesiz '
            'olduğunda (IRDS "tüm denekler": neredeyse hepsi doğru) doğruluk yanıltıcı, kappa\'ya '
            'bakın. IRDS "sadece hastalar" satırlarında yalnızca en az '
            f'{args.reference} doğru tekrarı olan 5 hasta kaldı; örneklem küçük.']
  lines += tuned_lines
  Path(args.report).parent.mkdir(parents=True, exist_ok=True)
  Path(args.report).write_text('\n'.join(lines) + '\n', encoding='utf-8')
  print(f'Report: {args.report}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
