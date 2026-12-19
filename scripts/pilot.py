"""Pilot / experiment workflow: protocol sheets, automatic labels, analysis.

1. Protocol for each participant (randomised order, one video per block):
     .venv/bin/python scripts/pilot.py protocol P01 P02 P03 --out out/pilot
   → out/pilot/P01_protocol.csv and out/pilot/P01_protocol.md (print this one)

2. Record each block as <participant>_B<nn>_<exercise>_<arm>_<view>.mp4, then run
   MediaPipe on them in batch mode:
     .venv/bin/python pose_analysis.py --headless <video folder> \
         --output-dir data/processed/pilot/mediapipe

3. Find the repetitions and give them the instructed labels:
     .venv/bin/python scripts/pilot.py label --landmarks data/processed/pilot/mediapipe \
         --out data/processed/pilot/labels.csv
   Two team members check every repetition on the video and write 1 (matches
   the instruction) or 0 into reviewer_1 / reviewer_2. Blocks with status
   'review' (not exactly 10 repetitions found) need start/end frames fixed.

4. Analysis (detection per exercise, view and error type, 2D vs 3D,
   repeatability, effect of the view, counting):
     .venv/bin/python scripts/pilot.py evaluate --labels data/processed/pilot/labels.csv \
         --landmarks data/processed/pilot/mediapipe --report out/pilot_results.md
   Rows a reviewer marked 0 are left out; --require-review also leaves out
   rows not yet confirmed by both reviewers.
"""
import argparse
import csv
import statistics
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.common import drop_depth, slice_frames  # noqa: E402
from datasets.rehab24_6 import load_mediapipe  # noqa: E402
from features import repetition_features  # noqa: E402
from personal import personal_rules, reference_from, relative_features  # noqa: E402
from pilot import (CORRECT, ERROR_TYPES, EXERCISES, REFERENCE_VIEW, VIEWS, icc_1_1,  # noqa: E402
                   instruction_sheet, label_block, make_protocol, parse_block_name,
                   protocol_rows)
from scoring import (Rules, evaluate as judge, leave_one_subject_out, metrics,  # noqa: E402
                     per_error_metrics)
from validation import agreement  # noqa: E402

LABEL_FIELDS = ('participant', 'block', 'file', 'exercise', 'arm', 'view', 'repetition', 'label',
                'start_frame', 'end_frame', 'found', 'status', 'reviewer_1', 'reviewer_2')
VIEW_TR = {'frontal': 'önden', 'oblique': '45°', 'lateral': 'yandan'}
SOURCES = {'2d': 'MediaPipe 2D', '3d': 'MediaPipe 3D'}


# --- 1. protocol --------------------------------------------------------------

def cmd_protocol(args):
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  for participant in args.participants:
    blocks = make_protocol(participant)
    with open(out / f'{participant}_protocol.csv', 'w', newline='', encoding='utf-8') as file:
      writer = csv.DictWriter(file, fieldnames=list(next(protocol_rows(blocks))))
      writer.writeheader()
      writer.writerows(protocol_rows(blocks))
    (out / f'{participant}_protocol.md').write_text(instruction_sheet(blocks), encoding='utf-8')
    print(f'{participant}: {len(blocks)} blocks, {sum(len(b.instructions) for b in blocks)} '
          f'repetitions → {out / (participant + "_protocol.md")}')
  return 0


# --- 2. labels ----------------------------------------------------------------

def frame_count(csv_path):
  with open(csv_path, newline='') as file:
    reader = csv.reader(file)
    column = next(reader).index('frame')
    return max((int(row[column]) for row in reader), default=0)


def load_block(landmark_dir, stem):
  world_csv = Path(landmark_dir) / f'{stem}_landmarks.csv'
  image_csv = Path(landmark_dir) / f'{stem}_image_landmarks.csv'
  return load_mediapipe(world_csv, image_csv, frame_count(image_csv))


def block_stems(landmark_dir):
  suffix = '_image_landmarks.csv'
  return sorted(p.name[:-len(suffix)] for p in Path(landmark_dir).glob(f'*{suffix}'))


def cmd_label(args):
  out = Path(args.out)
  if out.exists() and not args.force:
    print(f'{out} exists (reviewer columns may be filled in); use --force to overwrite.')
    return 1
  rows, protocols = [], {}
  for stem in block_stems(args.landmarks):
    participant = stem.split('_')[0]
    protocol = protocols.setdefault(participant, make_protocol(participant))
    block = parse_block_name(stem, protocol)
    if block is None:
      print(f'skipped {stem}: not a protocol block name')
      continue
    world, image = load_block(args.landmarks, stem)
    block_rows = label_block(block, world, image)
    rows += block_rows
    found = block_rows[0]['found'] if block_rows else 0
    print(f'{stem}: {found} repetitions{"" if found == len(block.instructions) else " → review"}')
  out.parent.mkdir(parents=True, exist_ok=True)
  with open(out, 'w', newline='', encoding='utf-8') as file:
    writer = csv.DictWriter(file, fieldnames=LABEL_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
  print(f'{len(rows)} repetitions → {out}')
  return 0


# --- 3. analysis --------------------------------------------------------------

def read_labels(path, require_review):
  with open(path, newline='', encoding='utf-8') as file:
    rows = list(csv.DictReader(file))
  kept = []
  for row in rows:
    reviews = (row.get('reviewer_1', ''), row.get('reviewer_2', ''))
    if '0' in reviews or not row['label']:
      continue
    if require_review and reviews != ('1', '1'):
      continue
    if row['status'] != 'ok' and reviews != ('1', '1'):
      continue          # count did not match and nobody checked the frames
    kept.append(row)
  return rows, kept


def add_features(rows, landmark_dir):
  cache = {}
  for row in rows:
    if row['file'] not in cache:
      world, image = load_block(landmark_dir, row['file'])
      cache = {row['file']: {'3d': world, '2d': drop_depth(image)}}
    frames = slice(int(row['start_frame']), int(row['end_frame']) + 1)
    for source, skeleton in cache[row['file']].items():
      row[source] = repetition_features(slice_frames(skeleton, frames), row['arm'],
                                        row['exercise'])
    row['correct'] = row['label'] == CORRECT
    row['subject'] = row['participant']
  return rows


def fmt_metrics(m):
  return (f"{m['accuracy']:.2f} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} | "
          f"{m['kappa']:.2f}")


def detection_section(rows):
  lines = ['## Doğru/hatalı ayrımı (Table 3 eşikleri)', '',
           'Pozitif sınıf = hatalı tekrar. "Kişisel": bloğun ilk 3 doğru tekrarı referans, '
           'kalan 7 tekrar test.', '',
           '| Hareket | Görünüş | Kaynak | n | Doğruluk | Kesinlik | Duyarlılık | F1 | Kappa | '
           'Kişisel: doğruluk (κ) | LOSO ayarlı: doğruluk (κ) |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
  for exercise in EXERCISES:
    for view in VIEWS:
      subset = [r for r in rows if r['exercise'] == exercise and r['view'] == view]
      if not subset:
        continue
      for source, source_name in SOURCES.items():
        rules = Rules.for_exercise(exercise)
        labels = [r['correct'] for r in subset]
        predictions = [judge(r[source], rules)[0] for r in subset]
        personal = personal_metrics(subset, source)
        tuned = '–'
        if len({r['subject'] for r in subset}) >= 2:
          tuned_predictions, _ = leave_one_subject_out([r[source] for r in subset], labels,
                                                       [r['subject'] for r in subset], rules)
          m = metrics(labels, tuned_predictions)
          tuned = f"{m['accuracy']:.2f} ({m['kappa']:.2f})"
        marker = ' (referans)' if REFERENCE_VIEW[exercise] == view else ''
        lines.append(f'| {exercise} | {VIEW_TR[view]}{marker} | {source_name} | {len(subset)} | '
                     f'{fmt_metrics(metrics(labels, predictions))} | {personal} | {tuned} |')
  return lines + ['']


def personal_metrics(subset, source):
  labels, predictions = [], []
  blocks = {}
  for row in subset:
    blocks.setdefault(row['file'], []).append(row)
  for block_rows in blocks.values():
    block_rows.sort(key=lambda r: int(r['repetition']))
    reference_rows = [r for r in block_rows if r['correct']][:3]
    if len(reference_rows) < 3:
      continue
    reference = reference_from([r[source] for r in reference_rows])
    for row in block_rows:
      if any(row is r for r in reference_rows):
        continue
      labels.append(row['correct'])
      predictions.append(judge(relative_features(row[source], reference), personal_rules())[0])
  if not labels or len(set(labels)) < 2:
    return '–'
  m = metrics(labels, predictions)
  return f"{m['accuracy']:.2f} ({m['kappa']:.2f})"


def error_type_section(rows, source='2d'):
  lines = ['## Hata tipine göre (MediaPipe 2D, Table 3 eşikleri)', '',
           'Her hata tipi ayrı: o hatayı içeren tekrarlar pozitif. Duyarlılık = talimat verilen '
           'hatanın yakalanma oranı; kesinlik = o mesajın doğru verilme oranı.', '',
           '| Hareket | Görünüş | ' + ' | '.join(ERROR_TYPES) + ' |',
           '|---|---|' + '---|' * len(ERROR_TYPES)]
  for exercise in EXERCISES:
    for view in VIEWS:
      subset = [r for r in rows if r['exercise'] == exercise and r['view'] == view]
      if not subset:
        continue
      rules = Rules.for_exercise(exercise)
      truth = [[] if r['correct'] else [r['label']] for r in subset]
      found = [judge(r[source], rules)[1] for r in subset]
      result = per_error_metrics(truth, found, ERROR_TYPES)
      cells = [f"D {result[e]['recall']:.2f} / K {result[e]['precision']:.2f}" for e in ERROR_TYPES]
      lines.append(f'| {exercise} | {VIEW_TR[view]} | ' + ' | '.join(cells) + ' |')
  return lines + ['', 'D = duyarlılık, K = kesinlik.', '']


def repeatability_section(rows):
  lines = ['## Tekrarlanabilirlik (doğru tekrarların tepe açısı)', '',
           'Kişi içi SD = her kişi-kol için 5 doğru tekrarın standart sapması (medyan). '
           'ICC(1,1): kişi-kol birimleri arasında, 5 tekrar.', '',
           '| Hareket | Görünüş | Kaynak | Kişi içi SD (°) | ICC(1,1) |', '|---|---|---|---|---|']
  for exercise in EXERCISES:
    for view in VIEWS:
      for source, source_name in SOURCES.items():
        groups = {}
        for r in rows:
          if r['exercise'] == exercise and r['view'] == view and r['correct']:
            groups.setdefault((r['participant'], r['arm']), []).append(r[source]['peak_angle'])
        if not groups:
          continue
        sds = [statistics.stdev(g) for g in groups.values() if len(g) >= 2]
        sd = f'{statistics.median(sds):.1f}' if sds else '–'
        icc = icc_1_1(list(groups.values()))
        lines.append(f'| {exercise} | {VIEW_TR[view]} | {source_name} | {sd} | '
                     f'{"–" if np.isnan(icc) else f"{icc:.2f}"} |')
  return lines + ['']


def agreement_section(rows):
  lines = ['## Uyum (Bland–Altman, doğru tekrarların tepe açısı)', '',
           'Görünüşler arası: aynı kişi-kolun referans görünüşteki ortalaması ile diğer '
           'görünüşteki ortalaması. 2D–3D: aynı tekrar.', '',
           '| Hareket | Karşılaştırma | n | Yanlılık (°) | Uyum sınırları (°) |', '|---|---|---|---|---|']

  def line(exercise, name, result):
    if result is None:
      return
    lines.append(f"| {exercise} | {name} | {result['n']} | {result['bias']:+.1f} | "
                 f"{result['loa_low']:+.1f} … {result['loa_high']:+.1f} |")

  for exercise in EXERCISES:
    reference = REFERENCE_VIEW[exercise]
    means = {}
    for r in rows:
      if r['exercise'] == exercise and r['correct']:
        means.setdefault((r['view'], r['participant'], r['arm']), []).append(r['2d']['peak_angle'])
    for view in VIEWS:
      if view == reference:
        continue
      keys = [(p, a) for (v, p, a) in means if v == reference and (view, p, a) in means]
      line(exercise, f'2D {VIEW_TR[reference]} − {VIEW_TR[view]}',
           agreement(np.array([np.mean(means[(reference, *k)]) for k in keys]),
                     np.array([np.mean(means[(view, *k)]) for k in keys])) if keys else None)
    for view in VIEWS:
      subset = [r for r in rows if r['exercise'] == exercise and r['view'] == view and r['correct']]
      if subset:
        line(exercise, f'{VIEW_TR[view]}: 3D − 2D',
             agreement(np.array([r['2d']['peak_angle'] for r in subset]),
                       np.array([r['3d']['peak_angle'] for r in subset])))
  return lines + ['']


def counting_section(all_rows):
  blocks = {}
  for r in all_rows:
    blocks[r['file']] = (r['view'], int(r['found']))
  lines = ['## Tekrar sayma', '', '| Görünüş | Blok | Tam 10 tekrar bulunan |', '|---|---|---|']
  for view in VIEWS:
    found = [n for v, n in blocks.values() if v == view]
    if found:
      lines.append(f'| {VIEW_TR[view]} | {len(found)} | {sum(n == 10 for n in found)} |')
  return lines + ['']


def cmd_evaluate(args):
  warnings.filterwarnings('ignore', category=RuntimeWarning)
  all_rows, rows = read_labels(args.labels, args.require_review)
  rows = add_features(rows, args.landmarks)
  participants = sorted({r['participant'] for r in rows})
  lines = ['# Pilot / deney sonuçları', '',
           f'{len(rows)} tekrar ({sum(r["correct"] for r in rows)} doğru), '
           f'{len(participants)} katılımcı: {", ".join(participants)}. Etiketlenen '
           f'{len(all_rows)} tekrardan {len(all_rows) - len(rows)} tanesi dışarıda kaldı '
           '(hakem 0 dedi, etiketsiz ya da sayısı tutmayan ve kontrol edilmemiş blok).', '']
  lines += counting_section(all_rows)
  lines += detection_section(rows)
  lines += error_type_section(rows)
  lines += repeatability_section(rows)
  lines += agreement_section(rows)
  Path(args.report).parent.mkdir(parents=True, exist_ok=True)
  Path(args.report).write_text('\n'.join(lines) + '\n', encoding='utf-8')
  print(f'Report: {args.report}')
  return 0


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  commands = parser.add_subparsers(dest='command', required=True)
  protocol = commands.add_parser('protocol', help='Write protocol sheets')
  protocol.add_argument('participants', nargs='+')
  protocol.add_argument('--out', default='out/pilot')
  label = commands.add_parser('label', help='Find repetitions and give instructed labels')
  label.add_argument('--landmarks', default='data/processed/pilot/mediapipe')
  label.add_argument('--out', default='data/processed/pilot/labels.csv')
  label.add_argument('--force', action='store_true')
  evaluate = commands.add_parser('evaluate', help='Analyse labelled repetitions')
  evaluate.add_argument('--labels', default='data/processed/pilot/labels.csv')
  evaluate.add_argument('--landmarks', default='data/processed/pilot/mediapipe')
  evaluate.add_argument('--report', default='out/pilot_results.md')
  evaluate.add_argument('--require-review', action='store_true')
  args = parser.parse_args(argv)
  return {'protocol': cmd_protocol, 'label': cmd_label, 'evaluate': cmd_evaluate}[args.command](args)


if __name__ == '__main__':
  raise SystemExit(main())
