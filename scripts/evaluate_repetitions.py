"""Test repetition counting on the continuous REHAB24-6 Ex1 videos.

The dataset's Segmentation.csv marks where each repetition starts and ends,
so it can check ``repetitions.segment_repetitions`` on whole recordings:

1. Counting: how many marked repetitions are found (recall), how many found
   ones are real (precision), and how far the found start/end frames are from
   the marks. A found repetition matches a marked one when they overlap by at
   least half (intersection over union ≥ 0.5).
2. End to end: the correct/incorrect rules run on the repetitions the counter
   found instead of the marked ones (leave-one-person-out tuning), so the whole
   chain video → MediaPipe → counting → features → rules is tested.

Needs the MediaPipe output of scripts/compare_rehab24_6.py step 1.
  .venv/bin/python scripts/evaluate_repetitions.py   # → out/repetitions_results.md
"""
import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import rehab24_6  # noqa: E402
from datasets.common import drop_depth, slice_frames  # noqa: E402
from features import arm_elevation, frame_features, repetition_features  # noqa: E402
from repetitions import COUNTING_ONE_EURO, segment_repetitions  # noqa: E402
from scoring import Rules, leave_one_subject_out, metrics  # noqa: E402

EXERCISE = 1
FPS = rehab24_6.FPS
SOURCES = (('mocap', None, 'Mocap (referans)'),
           ('2d', 'Camera17', 'MediaPipe 2D, Camera17'),
           ('3d', 'Camera17', 'MediaPipe 3D, Camera17'),
           ('2d', 'Camera18', 'MediaPipe 2D, Camera18'),
           ('3d', 'Camera18', 'MediaPipe 3D, Camera18'))
SIGNALS = {'elevation': 'bilek yüksekliği', 'theta': 'θ'}
SMOOTHING = {'butterworth': 'Butterworth (kayıt sonrası)', 'one_euro': 'One Euro (canlı)'}
MARGIN = int(2 * FPS)     # found repetitions this close to the marked span count


def iou(a, b):
  inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
  return max(0, inter) / (max(a[1], b[1]) - min(a[0], b[0]) + 1)


def match(marked, found):
  """Greedy one-to-one matching by overlap; returns {marked index: found index}."""
  pairs = sorted(((iou((m.first_frame, m.last_frame), (f.start, f.end)), i, j)
                  for i, m in enumerate(marked) for j, f in enumerate(found)), reverse=True)
  matched, used = {}, set()
  for overlap, i, j in pairs:
    if overlap < 0.5:
      break
    if i not in matched and j not in used:
      matched[i] = j
      used.add(j)
  return matched


def load_sources(root, mediapipe_dir, video_id):
  mocap = rehab24_6.load_mocap(rehab24_6.mocap_path(root, EXERCISE, video_id))
  skeletons = {('mocap', None): mocap}
  for camera in ('Camera17', 'Camera18'):
    stem = rehab24_6.video_path(root, EXERCISE, video_id, camera).stem
    world_csv = mediapipe_dir / f'{stem}_landmarks.csv'
    image_csv = mediapipe_dir / f'{stem}_image_landmarks.csv'
    if world_csv.exists() and image_csv.exists():
      world, image = rehab24_6.load_mediapipe(world_csv, image_csv, len(mocap))
      skeletons[('3d', camera)] = world
      skeletons[('2d', camera)] = drop_depth(image)
  return skeletons


def evaluate(root, mediapipe_dir):
  marked_all = rehab24_6.read_segmentation(root / 'Segmentation.csv', EXERCISE)
  videos = sorted({rep.video_id for rep in marked_all})
  counting = {}       # (source, camera, signal, smoothing) → totals
  end_to_end = {}     # (source, camera) → rows for classification
  for video_id in videos:
    marked = sorted((rep for rep in marked_all if rep.video_id == video_id),
                    key=lambda rep: rep.first_frame)
    arm = marked[0].arm
    span = (marked[0].first_frame - MARGIN, marked[-1].last_frame + MARGIN)
    for key, skeleton in load_sources(root, mediapipe_dir, video_id).items():
      signals = {'elevation': arm_elevation(skeleton, arm),
                 'theta': frame_features(skeleton, arm)['theta']}
      for signal_name, values in signals.items():
        for smoothing in SMOOTHING:
          found = [f for f in segment_repetitions(values, FPS, smoothing=smoothing)
                   if f.end >= span[0] and f.start <= span[1]]
          pairs = match(marked, found)
          totals = counting.setdefault(key + (signal_name, smoothing), {
              'marked': 0, 'found': 0, 'matched': 0, 'start': [], 'end': [],
              'exact_videos': 0, 'videos': 0})
          totals['marked'] += len(marked)
          totals['found'] += len(found)
          totals['matched'] += len(pairs)
          totals['videos'] += 1
          totals['exact_videos'] += len(found) == len(marked)
          for i, j in pairs.items():
            totals['start'].append((found[j].start - marked[i].first_frame) / FPS)
            totals['end'].append((found[j].end - marked[i].last_frame) / FPS)
          if signal_name == 'elevation' and smoothing == 'butterworth':
            rows = end_to_end.setdefault(key, [])
            for i, rep in enumerate(marked):
              row = {'person': rep.person, 'correct': rep.correct, 'video': video_id}
              row['marked'] = repetition_features(slice_frames(skeleton, rep.frames()), arm,
                                                  'abduction')
              row['found'] = (repetition_features(slice_frames(skeleton, found[pairs[i]].frames()),
                                                  arm, 'abduction') if i in pairs else None)
              rows.append(row)
  return counting, end_to_end


def loso(rows, which):
  usable = [r for r in rows if r[which] is not None
            and math.isfinite(r[which]['peak_angle'])]
  feature_rows = [r[which] for r in usable]
  labels = [r['correct'] for r in usable]
  predictions, _ = leave_one_subject_out(feature_rows, labels, [r['person'] for r in usable],
                                         Rules.for_exercise('abduction'))
  return len(usable), metrics(labels, predictions)


def write_report(counting, end_to_end, path):
  lines = ['# Tekrar sayma: REHAB24-6 Ex1 kesintisiz videolar', '',
           '`repetitions.py` tekrarları açı sinyalinden canlı akışta bulur. Burada 13 videonun '
           'tamamı baştan sona verildi ve bulunan tekrarlar Segmentation.csv\'deki işaretlerle '
           'karşılaştırıldı. Sayaç eşikleri bu veriye göre ayarlanmadı.', '',
           '- **Sinyal:** `bilek yüksekliği` = bileğin omuza göre yüksekliği / kol boyu, açıya '
           'çevrilmiş (0° kol aşağıda, 180° yukarıda); kolun hangi yöne kalktığından bağımsız. '
           '`θ` = kol–gövde açısı.',
           f'- **Filtre:** Butterworth 3 Hz, iki yönlü (kayıt sonrası). One Euro (canlı) sayım için '
           f'güçlü ayarla: min_cutoff {COUNTING_ONE_EURO["min_cutoff"]}, beta '
           f'{COUNTING_ONE_EURO["beta"]}. Bu iki değer bu veride seçildi (varsayılan 1.0/0.05 '
           'önden 2D\'de kesinliği 0.85\'e düşürüyordu); pilot verisinde yeniden kontrol edilmeli.',
           '- **Eşleşme:** bulunan ve işaretli tekrar en az yarı yarıya örtüşüyorsa (IoU ≥ 0.5).',
           '- **Başlangıç/bitiş farkı:** bulunan − işaretli, saniye (medyan). Veri setinde '
           'tekrarlar arka arkaya işaretlenmiş (bir tekrarın sonu = sonrakinin başı − 1), yani '
           'işaretli bitiş aradaki dinlenmeyi de içeriyor; bulunan bitiş ise kolun aşağı indiği an.',
           '']
  lines += ['## Sayım (bilek yüksekliği sinyali)', '',
            '| Kaynak | Filtre | İşaretli | Bulunan | Eşleşen | Kesinlik | Duyarlılık | '
            'Sayısı tam doğru video | Başlangıç farkı | Bitiş farkı |',
            '|---|---|---|---|---|---|---|---|---|---|']
  for source, camera, name in SOURCES:
    for smoothing, smoothing_name in SMOOTHING.items():
      t = counting.get((source, camera, 'elevation', smoothing))
      if not t:
        continue
      lines.append(
          f'| {name} | {smoothing_name} | {t["marked"]} | {t["found"]} | {t["matched"]} | '
          f'{t["matched"] / max(1, t["found"]):.2f} | {t["matched"] / t["marked"]:.2f} | '
          f'{t["exact_videos"]}/{t["videos"]} | {np.median(t["start"]):+.2f} s | '
          f'{np.median(t["end"]):+.2f} s |')
  lines += ['', '## θ ile sayım (karşılaştırma için, Butterworth)', '',
            'θ, kol kameraya doğru kalkınca 2D\'de sıçrıyor (kol resimde kısalıyor). Bu yüzden '
            'sayım için bilek yüksekliği kullanılıyor.', '',
            '| Kaynak | Kesinlik | Duyarlılık |', '|---|---|---|']
  for source, camera, name in SOURCES:
    t = counting.get((source, camera, 'theta', 'butterworth'))
    if t:
      lines.append(f'| {name} | {t["matched"] / max(1, t["found"]):.2f} | '
                   f'{t["matched"] / t["marked"]:.2f} |')
  lines += ['', '## Uçtan uca doğru/hatalı ayrımı', '',
            'Aynı kurallar (Table 3, kişiye göre ayrılmış eşik ayarı) iki kez: işaretli tekrar '
            'sınırlarıyla ve sayacın bulduğu sınırlarla. Bulunamayan tekrarlar ikinci satırda '
            'yok; kaç tane olduğu "Tekrar" sütununda görülüyor.', '',
            '| Kaynak | İşaretli sınırlar: tekrar | Doğruluk | Kappa | Bulunan sınırlar: tekrar | '
            'Doğruluk | Kappa |', '|---|---|---|---|---|---|---|']
  for source, camera, name in SOURCES:
    rows = end_to_end.get((source, camera))
    if not rows:
      continue
    n_marked, m_marked = loso(rows, 'marked')
    n_found, m_found = loso(rows, 'found')
    lines.append(f'| {name} | {n_marked} | {m_marked["accuracy"]:.2f} | '
                 f'{m_marked["kappa"]:.2f} | {n_found} | {m_found["accuracy"]:.2f} | '
                 f'{m_found["kappa"]:.2f} |')
    print(f'{name}: marked acc {m_marked["accuracy"]:.2f} | found ({n_found}) acc '
          f'{m_found["accuracy"]:.2f}')
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--root', default='data/raw/rehab24_6')
  parser.add_argument('--mediapipe-dir', default='data/processed/rehab24_6/mediapipe')
  parser.add_argument('--report', default='out/repetitions_results.md')
  args = parser.parse_args(argv)
  warnings.filterwarnings('ignore', category=RuntimeWarning)
  counting, end_to_end = evaluate(Path(args.root), Path(args.mediapipe_dir))
  for (source, camera, signal, smoothing), t in sorted(counting.items(), key=str):
    print(f'{source} {camera} {signal} {smoothing}: P {t["matched"] / max(1, t["found"]):.2f} '
          f'R {t["matched"] / t["marked"]:.2f}')
  write_report(counting, end_to_end, Path(args.report))
  print(f'Report: {args.report}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
