"""Compare MediaPipe (one video camera) with OptiTrack mocap on REHAB24-6 Ex1.

Ex1 is arm abduction with the right arm: 178 repetitions by 9 people. Two
cameras film every repetition at the same time from directions 90° apart, so
each repetition is seen twice: Camera17 sees the person from the front or in
half-profile, Camera18 from the side or in the other half-profile. The mocap
skeleton recorded at the same time is the reference.

1. Run MediaPipe on the videos (about an hour on an M3 CPU):
     .venv/bin/python pose_analysis.py --headless data/raw/rehab24_6/videos/Ex1 \\
         --output-dir data/processed/rehab24_6/mediapipe --num-poses 2
2. .venv/bin/python scripts/compare_rehab24_6.py
   → out/rehab24_6_results.md, out/rehab24_6_check.png and
     data/processed/rehab24_6/repetitions.csv

Sources compared with mocap:
  MediaPipe 3D  world landmarks in metres (what pose_processing uses)
  MediaPipe 2D  image landmarks with depth dropped (the angle seen in the picture)
"""
import argparse
import csv
import math
import statistics
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import rehab24_6  # noqa: E402
from datasets.common import INDEX, Skeleton  # noqa: E402
from features import frame_features, repetition_features  # noqa: E402
from scoring import (PLANE_SEARCH_SPACE, Rules, evaluate, leave_one_subject_out,  # noqa: E402
                     metrics)
from validation import agreement, best_lag  # noqa: E402

EXERCISE = 1
RULE_EXERCISE = 'abduction'
CAMERAS = ('Camera17', 'Camera18')
SOURCES = ('3d', '2d')
SOURCE_NAMES = {'mocap': 'Mocap (referans)', '3d': 'MediaPipe 3D', '2d': 'MediaPipe 2D'}
VIEW_NAMES = {'front': 'önden', 'half-profile': 'yarım profil', 'side': 'yandan'}
# Each (camera, view) pair that occurs in Ex1, in the order the report lists them.
VIEWS = (('Camera17', 'front'), ('Camera17', 'half-profile'),
         ('Camera18', 'half-profile'), ('Camera18', 'side'))
ANGLES = {'theta': 'θ (kol–gövde)', 'elbow': 'dirsek'}
ARM_JOINTS = ('shoulder', 'elbow', 'wrist')
MIN_COVERAGE = 0.5          # a repetition needs a detected person in half its frames
MAX_LAG = 15
FEATURE_KEYS = ('peak_angle', 'neutral_angle', 'rom', 'duration_s', 'mean_omega',
                'trunk_lean_change', 'shoulder_elevation', 'elbow_min', 'plane_angle')
# Report names of the features, and how many decimals they get.
FEATURE_NAMES = {'peak_angle': ('Tepe θ', 1), 'rom': ('ROM', 1), 'duration_s': ('Süre (s)', 1),
                 'mean_omega': ('Ort. açısal hız', 0),
                 'trunk_lean_change': ('Gövde eğimi değişimi', 1),
                 'shoulder_elevation': ('Omuz yükselmesi', 2),
                 'elbow_min': ('En küçük dirsek', 1), 'plane_angle': ('Kol düzlemi', 1)}

# Chart colours (validated categorical slots 1–2; mocap is the neutral reference ink).
INK, INK_SECONDARY, GRID = '#191919', '#666666', '#e6e6e6'
SERIES = {'3d': '#257de0', '2d': '#f47230'}


def view_label(camera, view, depth=None, newline=False):
  """Name a camera view; ``depth`` = exercising shoulder's depth minus the other's (m).

  MediaPipe world z grows away from the camera, so a negative depth means the
  exercising arm's side faces the camera.
  """
  note = ''
  if view != 'front' and depth is not None and math.isfinite(depth):
    if depth < -0.1:
      note = ', kol kameraya dönük'
    elif depth > 0.1:
      note = ', kol kameradan uzak'
  name = VIEW_NAMES[view] + note
  return f'{name}\n({camera})' if newline else f'{name} ({camera})'


def flatten(skeleton):
  """Drop image depth so angles are those seen in the picture (pixels, y down)."""
  points = skeleton.points.copy()
  points[:, :, 2] = 0.0
  return Skeleton(points, skeleton.visibility, skeleton.fps, dict(skeleton.meta))


def segment(skeleton, frames):
  return Skeleton(skeleton.points[frames], skeleton.visibility[frames], skeleton.fps,
                  dict(skeleton.meta))


def video_frame_count(path):
  cap = cv2.VideoCapture(str(path))
  try:
    return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  finally:
    cap.release()


def repetition_row(rep, camera, view, source, coverage, features):
  return {'video': rep.video_id, 'repetition': rep.number, 'person': rep.person,
          'arm': rep.arm, 'correct': rep.correct, 'lights_on': rep.lights_on,
          'camera': camera, 'view': view, 'source': source, 'coverage': coverage,
          **{key: features.get(key, float('nan')) for key in FEATURE_KEYS}}


def analyse(root, mediapipe_dir):
  repetitions = rehab24_6.read_segmentation(root / 'Segmentation.csv', EXERCISE)
  by_video = defaultdict(list)
  for rep in repetitions:
    by_video[rep.video_id].append(rep)

  result = {
      'repetitions': repetitions,
      'rows': [],
      # (camera, view, source) → angle → [reference values, estimated values]
      'frames': defaultdict(lambda: {angle: ([], []) for angle in ANGLES}),
      'sync': [],
      'detected': defaultdict(list),        # (camera, view) → per-frame detected flags
      'arm_visibility': defaultdict(list),  # (camera, view) → per-frame min arm visibility
      'lights': defaultdict(lambda: ([], [])),  # (camera, view, source, lights_on) → θ ref, est
      'jitter': defaultdict(list),          # (camera, view, source) → |Δθ| per frame
      'series': {},                         # (video, camera) → per-frame θ, for the chart
      'missing': [],
      'shoulder_depth': defaultdict(list),  # (camera, view) → per-rep median depth difference
  }
  for video_id, reps in sorted(by_video.items()):
    mocap = rehab24_6.load_mocap(rehab24_6.mocap_path(root, EXERCISE, video_id))
    total = len(mocap)
    sides = sorted({rep.arm for rep in reps})
    reference = {side: frame_features(mocap, side) for side in sides}
    inside = np.zeros(total, dtype=bool)
    for rep in reps:
      inside[rep.frames()] = True
      result['jitter'][('', '', 'mocap')].extend(
          np.abs(np.diff(reference[rep.arm]['theta'][rep.frames()])).tolist())
      features = repetition_features(segment(mocap, rep.frames()), rep.arm, RULE_EXERCISE)
      result['rows'].append(repetition_row(rep, '', '', 'mocap', 1.0, features))

    for camera in CAMERAS:
      video = rehab24_6.video_path(root, EXERCISE, video_id, camera)
      world_csv = mediapipe_dir / f'{video.stem}_landmarks.csv'
      image_csv = mediapipe_dir / f'{video.stem}_image_landmarks.csv'
      if not (world_csv.exists() and image_csv.exists()):
        result['missing'].append(video.name)
        continue
      world, image = rehab24_6.load_mediapipe(world_csv, image_csv, total)
      skeletons = {'3d': world, '2d': flatten(image)}
      estimates = {source: {side: frame_features(skeleton, side) for side in sides}
                   for source, skeleton in skeletons.items()}
      arm = reps[0].arm
      lag, r = best_lag(np.where(inside, reference[arm]['theta'], np.nan),
                        estimates['2d'][arm]['theta'], MAX_LAG)
      result['sync'].append({'video': video_id, 'camera': camera, 'lag': lag, 'r': r,
                             'video_frames': video_frame_count(video), 'mocap_frames': total})
      result['series'][(video_id, camera)] = {
          'mocap': reference[arm]['theta'],
          **{source: estimates[source][arm]['theta'] for source in SOURCES}}

      for rep in reps:
        view, frames = rep.view(camera), rep.frames()
        other = 'left' if rep.arm == 'right' else 'right'
        depth = (world.points[frames, INDEX[f'{rep.arm}_shoulder'], 2]
                 - world.points[frames, INDEX[f'{other}_shoulder'], 2])
        if np.isfinite(depth).any():
          result['shoulder_depth'][(camera, view)].append(float(np.nanmedian(depth)))
        detected = np.isfinite(world.points[frames, INDEX[f'{rep.arm}_shoulder'], 0])
        coverage = float(detected.mean())
        result['detected'][(camera, view)].extend(detected.tolist())
        joints = [INDEX[f'{rep.arm}_{joint}'] for joint in ARM_JOINTS]
        arm_visibility = world.visibility[frames][:, joints].min(axis=1)
        result['arm_visibility'][(camera, view)].extend(arm_visibility[detected].tolist())
        for source, skeleton in skeletons.items():
          for angle in ANGLES:
            references, values = result['frames'][(camera, view, source)][angle]
            references.extend(reference[rep.arm][angle][frames].tolist())
            values.extend(estimates[source][rep.arm][angle][frames].tolist())
          result['jitter'][(camera, view, source)].extend(
              np.abs(np.diff(estimates[source][rep.arm]['theta'][frames])).tolist())
          references, values = result['lights'][(camera, view, source, rep.lights_on)]
          references.extend(reference[rep.arm]['theta'][frames].tolist())
          values.extend(estimates[source][rep.arm]['theta'][frames].tolist())
          features = (repetition_features(segment(skeleton, frames), rep.arm, RULE_EXERCISE)
                      if coverage >= MIN_COVERAGE else {})
          result['rows'].append(repetition_row(rep, camera, view, source, coverage, features))
  result['view_labels'] = {
      key: (lambda depth: (view_label(*key, depth), view_label(*key, depth, newline=True)))(
          float(np.median(values)) if values else None)
      for key, values in result['shoulder_depth'].items()}
  return result


def chart_label(result, camera, view):
  """Short, wrapped view name for chart ticks."""
  full = label_of(result, camera, view)
  base = {'front': 'önden', 'half-profile': '45°', 'side': 'yandan'}[view]
  note = ''
  if 'kameraya dönük' in full:
    note = ', kol\nkameraya dönük'
  elif 'kameradan uzak' in full:
    note = ', kol\nkameradan uzak'
  return f'{base}{note}\n{camera.replace("Camera", "Cam")}'


def label_of(result, camera, view, newline=False):
  labels = result.get('view_labels', {}).get((camera, view))
  if labels:
    return labels[1] if newline else labels[0]
  return view_label(camera, view, newline=newline)


def fmt(value, digits=1, signed=False):
  if value is None or not math.isfinite(value):
    return '–'
  return f'{value:+.{digits}f}' if signed else f'{value:.{digits}f}'


def peak_agreement(rows, camera, view, source, key='peak_angle'):
  reference = {(r['video'], r['repetition']): r[key] for r in rows if r['source'] == 'mocap'}
  pairs = [(reference[(r['video'], r['repetition'])], r[key]) for r in rows
           if r['source'] == source and r['camera'] == camera and r['view'] == view]
  if not pairs:
    return None
  ref, est = zip(*pairs)
  return agreement(ref, est)


def classify(rows, start, plane_rule=False):
  """Proposal thresholds and leave-one-person-out tuned thresholds on one source."""
  usable = [r for r in rows if all(math.isfinite(r[key]) for key in
                                   ('peak_angle', 'trunk_lean_change', 'shoulder_elevation',
                                    'elbow_min', 'duration_s'))]
  labels = [r['correct'] for r in usable]
  default = metrics(labels, [evaluate(r, start)[0] for r in usable])
  predictions, fold_rules = leave_one_subject_out(
      usable, labels, [r['person'] for r in usable], start,
      search_space=PLANE_SEARCH_SPACE if plane_rule else None)
  return len(usable), default, metrics(labels, predictions), fold_rules


def person_errors(rows, keys=('peak_angle', 'rom', 'duration_s', 'trunk_lean_change',
                              'shoulder_elevation', 'elbow_min', 'plane_angle'), z_limit=2.0):
  """For each person: features whose incorrect-rep median is far from the correct reps.

  "Far" = more than ``z_limit`` standard deviations of the person's correct reps.
  """
  found = {}
  for person in sorted({r['person'] for r in rows}):
    mine = [r for r in rows if r['person'] == person]
    notes = []
    for key in keys:
      ok = [r[key] for r in mine if r['correct'] and math.isfinite(r[key])]
      bad = [r[key] for r in mine if not r['correct'] and math.isfinite(r[key])]
      if len(ok) < 3 or not bad:
        continue
      spread = statistics.pstdev(ok) or 1e-9
      z = (statistics.median(bad) - statistics.median(ok)) / spread
      if abs(z) > z_limit:
        notes.append((abs(z), key, statistics.median(ok), statistics.median(bad)))
    found[person] = sorted(notes, reverse=True)
  return found


def feature_sources(rows):
  """(name, rows) for mocap and every MediaPipe source × camera."""
  sources = [('Mocap (referans)', [r for r in rows if r['source'] == 'mocap'])]
  for camera in CAMERAS:
    for source in SOURCES:
      sources.append((f'{SOURCE_NAMES[source]}, {camera}',
                      [r for r in rows if r['source'] == source and r['camera'] == camera]))
  return [(name, subset) for name, subset in sources if subset]


def run_classification(rows):
  start = Rules.for_exercise(RULE_EXERCISE)
  classification = {}
  for name, subset in feature_sources(rows):
    n, default, tuned, _ = classify(subset, start)
    plane = None
    if 'MediaPipe 2D' not in name:      # the plane is not measurable in 2D
      _, _, plane, _ = classify(subset, start, plane_rule=True)
    classification[name] = (n, default, tuned, plane)
  return classification


def frame_stats(result, camera, view, source, angle='theta'):
  pairs = result['frames'].get((camera, view, source))
  return agreement(*pairs[angle]) if pairs else None


def summary_lines(result, classification):
  """Key results in a few sentences, computed from the tables below."""
  rows = result['rows']

  def title(camera, view):
    text = label_of(result, camera, view)
    return text[:1].upper() + text[1:]

  lines = ['## Özet', '']
  front = {source: frame_stats(result, 'Camera17', 'front', source) for source in SOURCES}
  front_peak = {source: peak_agreement(rows, 'Camera17', 'front', source) for source in SOURCES}
  if front['2d'] and front['3d'] and front_peak['2d'] and front_peak['3d']:
    lines.append(
        f'- **Önden (proposal\'da abdüksiyonun referans görünüşü):** MediaPipe 2D, θ açısını kare '
        f'bazında ortalama {fmt(front["2d"]["mae"])}° hatayla ölçüyor (r = {front["2d"]["r"]:.3f}). '
        f'3D\'nin hatası {fmt(front["3d"]["mae"])}°; açıyı sistematik olarak '
        f'{fmt(-front["3d"]["bias"])}° küçük ölçüyor. Tekrarın tepe açısında 2D ortalama '
        f'{fmt(front_peak["2d"]["bias"], signed=True)}° fark veriyor (tekrarların %95\'i '
        f'{fmt(front_peak["2d"]["loa_low"], signed=True)}° … {fmt(front_peak["2d"]["loa_high"], signed=True)}° '
        f'arasında), 3D {fmt(front_peak["3d"]["bias"], signed=True)}°.')
  oblique = {source: frame_stats(result, 'Camera17', 'half-profile', source) for source in SOURCES}
  if oblique['2d'] and oblique['3d']:
    lines.append(
        f'- **{title("Camera17", "half-profile")}:** proposal\'daki 45° görünüşe denk '
        f'geliyor. Hata 2D\'de {fmt(oblique["2d"]["mae"])}°, 3D\'de {fmt(oblique["3d"]["mae"])}°. '
        'Kol kameraya doğru hareket ettiği için resimde kısalıyor.')
  away = frame_stats(result, 'Camera18', 'half-profile', '2d')
  if away:
    lines.append(
        f'- **{title("Camera18", "half-profile")}:** 2D hatası {fmt(away["mae"])}°; kolun '
        'yolu bu kameraya daha yandan göründüğü için kameraya dönük 45° görünüşten daha iyi.')
  side = {source: frame_stats(result, 'Camera18', 'side', source) for source in SOURCES}
  if side['2d'] and side['3d']:
    lines.append(
        f'- **{title("Camera18", "side")}:** kullanılamaz (3D {fmt(side["3d"]["mae"])}°, '
        f'2D {fmt(side["2d"]["mae"])}° hata; kol neredeyse her karede görünmez). Proposal\'ın yan '
        'görünüşünde çalışan kol kameraya dönük; o görünüş bu veri setinde yok.')
  mocap = classification.get('Mocap (referans)')
  mp2d = classification.get('MediaPipe 2D, Camera17')
  mp3d = classification.get('MediaPipe 3D, Camera17')
  if mocap and mp2d and mp3d:
    ok_peaks = [r['peak_angle'] for r in rows if r['source'] == 'mocap' and r['correct']]
    proposal = [value[1]['accuracy'] for value in classification.values()]
    lines.append(
        f'- **Doğru/hatalı ayrımı (kişiye göre ayrılmış eşik ayarı):** Camera17 görüntüsünden '
        f'(önden ve kol kameraya dönük 45°) '
        f'MediaPipe 2D {mp2d[2]["accuracy"]:.2f} (κ {mp2d[2]["kappa"]:.2f}), 3D '
        f'{mp3d[2]["accuracy"]:.2f} (κ {mp3d[2]["kappa"]:.2f}); aynı kurallar mocap ile '
        f'{mocap[2]["accuracy"]:.2f} (κ {mocap[2]["kappa"]:.2f}). Yani MediaPipe\'ın açı hatası '
        'ayrımı mocap\'e göre kötüleştirmiyor; 178 tekrarda doğruluğun belirsizliği zaten ±0.07 '
        'civarı. '
        f'Proposal eşikleri değişmeden doğruluk {min(proposal):.2f}–{max(proposal):.2f}: '
        f'doğru tekrarların tepe θ medyanı mocap\'te {statistics.median(ok_peaks):.0f}°, '
        '150° hedefinin altında.')
  mocap_rows = [r for r in rows if r['source'] == 'mocap']
  drift = [person for person, notes in person_errors(mocap_rows).items()
           if any(key == 'plane_angle' and bad - ok >= 10 for _, key, ok, bad in notes)]
  plane_front = peak_agreement(rows, 'Camera17', 'front', '3d', key='plane_angle')
  if mocap and mp3d and mocap[3] and mp3d[3]:
    lines.append(
        f'- **Table 3\'te olmayan hata:** {len(drift)}/{len({r["person"] for r in mocap_rows})} '
        'kişinin hatalı tekrarlarında kol en az 10° öne kayıyor (yana değil öne kaldırıyor). '
        f'İsteğe bağlı düzlem kuralıyla doğruluk mocap\'te {mocap[2]["accuracy"]:.2f} → '
        f'{mocap[3]["accuracy"]:.2f}, MediaPipe 3D\'de {mp3d[2]["accuracy"]:.2f} → '
        f'{mp3d[3]["accuracy"]:.2f}. MediaPipe 3D kol düzlemini önden '
        f'{fmt(plane_front["mae"]) if plane_front else "–"}° hatayla ölçüyor; 2D göremiyor.')
  return lines + ['']


def write_report(result, path, chart_name):
  rows = result['rows']
  repetitions = result['repetitions']
  persons = sorted({rep.person for rep in repetitions})
  n_correct = sum(rep.correct for rep in repetitions)
  lines = [
      '# REHAB24-6 Ex1 (kol abdüksiyonu): MediaPipe ile mocap karşılaştırması', '',
      f'{len(repetitions)} tekrar ({n_correct} doğru, {len(repetitions) - n_correct} hatalı), '
      f'{len(persons)} kişi, sağ kol. Her tekrar iki kamerayla aynı anda çekilmiş; kameralar '
      'birbirine 90° açılı. Referans, aynı anda kaydedilmiş OptiTrack mocap iskeleti.', '',
      '- **MediaPipe 3D:** world landmark noktaları (metre), Umut\'un `pose_processing` kodunun '
      'kullandığı çıktı.',
      '- **MediaPipe 2D:** görüntü noktaları, derinlik atılmış (resimde görünen açı).',
      '- **θ:** üst kol (omuz→dirsek) ile gövde (omuz→kalça) arasındaki açı, proposal\'daki '
      'tanım. **Dirsek:** omuz–dirsek–bilek açısı (180° = düz kol).',
      '- Hata = MediaPipe − mocap. Sadece Segmentation.csv\'deki tekrar karelerine bakıldı.', '']
  if result['missing']:
    lines += [f'Eksik MediaPipe çıktısı: {", ".join(result["missing"])}', '']
  classification = run_classification(rows)
  lines += summary_lines(result, classification)

  sync = result['sync']
  good = [s for s in sync if math.isfinite(s['r']) and s['r'] >= 0.9]
  lags = sorted({s['lag'] for s in good})
  extra = max((abs(s['mocap_frames'] - s['video_frames']) for s in sync), default=0)
  lines += ['## Senkronizasyon', '',
            f'Video ve mocap kare sayıları en fazla {extra} kare farklı (mocap\'in sonunda fazladan '
            'kare). θ eğrilerinin en iyi örtüştüğü kayma, MediaPipe\'ın iyi çalıştığı (r ≥ 0.9) '
            f'{len(good)}/{len(sync)} video–kamera çiftinde '
            f'{", ".join(f"{lag:+d}" for lag in lags) or "–"} kare. Bu yüzden kareler '
            'kaydırılmadan eşlendi.', '']

  lines += ['## Kare bazında açı hatası', '',
            '| Görünüş | Kaynak | Kişi bulundu | Kol görünürlüğü < 0.5 | θ MAE | '
            'θ ortalama fark | θ r | θ titreşimi | Dirsek MAE | Dirsek ortalama fark |',
            '|---|---|---|---|---|---|---|---|---|---|']
  for camera, view in VIEWS:
    detected = result['detected'].get((camera, view))
    if not detected:
      continue
    visibility = np.asarray(result['arm_visibility'][(camera, view)])
    for source in SOURCES:
      pairs = result['frames'][(camera, view, source)]
      theta = agreement(*pairs['theta'])
      elbow = agreement(*pairs['elbow'])
      if theta is None:
        continue
      lines.append(
          f'| {label_of(result, camera, view)} | {SOURCE_NAMES[source]} | '
          f'%{100 * np.mean(detected):.0f} | %{100 * np.mean(visibility < 0.5):.0f} | '
          f'{fmt(theta["mae"])}° | {fmt(theta["bias"], signed=True)}° | {fmt(theta["r"], 3)} | '
          f'{fmt(np.nanmean(result["jitter"][(camera, view, source)]), 2)}° | '
          f'{fmt(elbow["mae"])}° | {fmt(elbow["bias"], signed=True)}° |')
  mocap_jitter = np.nanmean(result['jitter'][('', '', 'mocap')])
  lines += ['', '"Kol görünürlüğü < 0.5": MediaPipe\'ın sağ omuz, dirsek veya bilekten birini '
            'görünmez saydığı karelerin oranı. Umut\'un kodu bu tür kareleri (en az iki gövde/kol '
            'noktası < 0.5) açı hesabından çıkarıyor. "θ titreşimi": ardışık kareler arasındaki '
            f'ortalama |Δθ|; mocap\'te {mocap_jitter:.2f}°.', '']

  lines += ['## Tekrar başına tepe açısı (Bland–Altman)', '',
            'Kuralların kullandığı değer her tekrarın tepe θ açısı. Uyum sınırları = ortalama fark '
            '± 1.96 SS: tekrarların %95\'inin hatası bu aralıkta.', '',
            '| Görünüş | Kaynak | Tekrar | Ortalama fark | Uyum sınırları | MAE | ROM MAE | '
            'Kol düzlemi MAE |', '|---|---|---|---|---|---|---|---|']
  for camera, view in VIEWS:
    for source in SOURCES:
      peak = peak_agreement(rows, camera, view, source)
      rom = peak_agreement(rows, camera, view, source, key='rom')
      plane = peak_agreement(rows, camera, view, source, key='plane_angle') if source == '3d' else None
      if peak is None:
        continue
      lines.append(f'| {label_of(result, camera, view)} | {SOURCE_NAMES[source]} | {peak["n"]} | '
                   f'{fmt(peak["bias"], signed=True)}° | {fmt(peak["loa_low"], signed=True)}° … '
                   f'{fmt(peak["loa_high"], signed=True)}° | {fmt(peak["mae"])}° | '
                   f'{fmt(rom["mae"]) if rom else "–"}° | '
                   f'{fmt(plane["mae"]) + "°" if plane else "–"} |')
  lines += ['', '"Kol düzlemi": kolun yükseldiği düzlem (0° = tam yana, +90° = öne), hareketin üst '
            'yarısının medyanı. Sadece 3D noktalardan ölçülebilir.', '']

  lines += ['', '## Işık açık / kapalı (θ MAE)', '',
            '| Görünüş | Kaynak | Işık açık | Işık kapalı |', '|---|---|---|---|']
  for camera, view in VIEWS:
    for source in SOURCES:
      values = []
      for lights_on in (True, False):
        pairs = result['lights'].get((camera, view, source, lights_on))
        stats = agreement(*pairs) if pairs else None
        values.append(f'{fmt(stats["mae"])}° (n={stats["n"]})' if stats else '–')
      if values != ['–', '–']:
        lines.append(f'| {label_of(result, camera, view)} | {SOURCE_NAMES[source]} | {values[0]} | '
                     f'{values[1]} |')

  lines += ['', '## Kural tabanlı doğru/hatalı ayrımı', '',
            'Aynı özellikler ve kurallar (scoring.py), bir kez mocap iskeletiyle bir kez de '
            'MediaPipe çıktısıyla. Pozitif sınıf = hatalı tekrar. Eşik ayarı kişiye göre ayrılmış '
            '(leave-one-person-out). Hatalar kişiye göre değişiyor ("fizyoterapist her kişiye '
            'farklı hatalar önerdi"), bu yüzden bu, bir doğruluk tavanı değil, iki kaynağın '
            'karşılaştırması.', '',
            '"+ düzlem kuralı": Table 3\'e ek olarak isteğe bağlı "kol öne/arkaya kaydı" kuralı da '
            'ayarlanıyor (proposal\'da yok; scoring.py\'de varsayılan olarak kapalı).', '',
            '| Kaynak | Tekrar | Proposal eşikleri: doğruluk | LOSO (Table 3): doğruluk | Kappa | '
            'LOSO + düzlem kuralı: doğruluk | Kappa |', '|---|---|---|---|---|---|---|']
  for name, (n, default, tuned, plane) in classification.items():
    plane_cells = f'{plane["accuracy"]:.2f} | {plane["kappa"]:.2f}' if plane else '– | –'
    lines.append(f'| {name} | {n} | {default["accuracy"]:.2f} | {tuned["accuracy"]:.2f} | '
                 f'{tuned["kappa"]:.2f} | {plane_cells} |')
  mocap_rows = [r for r in rows if r['source'] == 'mocap']
  lines += ['', '### Kişi bazında hata tipleri (mocap\'e göre)', '',
            'Fizyoterapist her kişiye farklı hatalar yaptırmış. Hatalı tekrarların medyanı, aynı '
            'kişinin doğru tekrarlarından 2 standart sapmadan fazla uzaklaşan özellikler '
            '(doğru → hatalı):', '']
  for person, notes in person_errors(mocap_rows).items():
    text = '; '.join(f'{FEATURE_NAMES[key][0]} {fmt(ok, FEATURE_NAMES[key][1])} → '
                     f'{fmt(bad, FEATURE_NAMES[key][1])}' for _, key, ok, bad in notes[:3])
    lines.append(f'- Kişi {person}: {text or "belirgin fark yok"}')
  lines += ['', 'Doğru / hatalı tekrarlarda özellik medyanları:', '',
            '| Kaynak | ' + ' | '.join(FEATURE_NAMES[key][0] for key in FEATURE_NAMES
                                       if key != 'mean_omega') + ' |',
            '|---|' + '---|' * (len(FEATURE_NAMES) - 1)]
  for name, subset in feature_sources(rows):
    cells = []
    for key in (key for key in FEATURE_NAMES if key != 'mean_omega'):
      digits = FEATURE_NAMES[key][1]
      if key == 'plane_angle' and 'MediaPipe 2D' in name:
        cells.append('–')                # not measurable from image points
        continue
      medians = []
      for correct in (True, False):
        values = [r[key] for r in subset if r['correct'] == correct and math.isfinite(r[key])]
        medians.append(fmt(statistics.median(values), digits) if values else '–')
      cells.append(' / '.join(medians))
    lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
  elbow_2d = {correct: [r['elbow_min'] for r in rows if r['source'] == '2d'
                        and r['camera'] == 'Camera17' and r['correct'] == correct
                        and math.isfinite(r['elbow_min'])] for correct in (True, False)}
  if all(elbow_2d.values()):
    ok, bad = statistics.median(elbow_2d[True]), statistics.median(elbow_2d[False])
    if ok - bad > 20:
      lines += ['', f'Not: Camera17\'de 2D en küçük dirsek açısı hatalı tekrarlarda {bad:.0f}° '
                f'(doğrularda {ok:.0f}°). Kol kameraya doğru öne gelince resimde kısalıyor ve '
                'dirsek bükülmüş görünüyor. Dirsek kuralı bu yüzden öne kayma hatalarını dolaylı '
                'olarak yakalıyor; bu bilinçli bir ölçüm değil, kamera açısına bağlı bir etki.']
  lines += ['', f'![θ örneği ve görünüşe göre hata]({chart_name})', '']
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text('\n'.join(lines), encoding='utf-8')
  return classification


def plot(result, path, video_id, camera, repetitions_to_show=3):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK_SECONDARY,
                       'xtick.color': INK_SECONDARY, 'ytick.color': INK_SECONDARY,
                       'axes.edgecolor': GRID, 'axes.linewidth': 0.8})
  figure, (series_axis, bar_axis) = plt.subplots(
      1, 2, figsize=(11.5, 4.0), dpi=200, gridspec_kw={'width_ratios': [1.45, 1.1]})

  reps = sorted((rep for rep in result['repetitions'] if rep.video_id == video_id),
                key=lambda rep: rep.first_frame)[:repetitions_to_show]
  first, last = reps[0].first_frame, reps[-1].last_frame + 1
  series = result['series'][(video_id, camera)]
  seconds = np.arange(first, last) / rehab24_6.FPS
  view = reps[0].view(camera)
  labels = {'mocap': 'Mocap (referans)', '3d': 'MediaPipe 3D', '2d': 'MediaPipe 2D'}
  colours = {'mocap': INK, **SERIES}
  ends = []
  for key in ('mocap', '3d', '2d'):
    values = series[key][first:last]
    series_axis.plot(seconds, values, color=colours[key], linewidth=1.5, label=labels[key])
    finite = np.flatnonzero(np.isfinite(values))
    if len(finite):
      ends.append([float(np.nanmean(values[finite[-15:]])), key])
  # Direct labels at the right edge, pushed apart so they never overlap.
  ends.sort()
  for index in range(1, len(ends)):
    ends[index][0] = max(ends[index][0], ends[index - 1][0] + 12.0)
  for y, key in ends:
    series_axis.annotate(labels[key], (seconds[-1], y), xytext=(6, 0),
                         textcoords='offset points', va='center', fontsize=8, color=INK)
  series_axis.set_title(f'θ, {video_id} ilk {len(reps)} tekrar, {label_of(result, camera, view)}',
                        loc='left', fontsize=10, color=INK)
  series_axis.set_xlabel('Zaman (s)')
  series_axis.set_ylabel('θ (°)')
  series_axis.set_xlim(seconds[0], seconds[-1] + (seconds[-1] - seconds[0]) * 0.22)
  series_axis.legend(loc='upper left', frameon=False, fontsize=8, ncol=3)
  series_axis.set_ylim(0, 205)          # headroom for the legend above the peaks
  series_axis.set_yticks(range(0, 181, 30))

  names, values = [], {source: [] for source in SOURCES}
  for cam, view_name in VIEWS:
    if not result['detected'].get((cam, view_name)):
      continue
    names.append(chart_label(result, cam, view_name))
    for source in SOURCES:
      stats = agreement(*result['frames'][(cam, view_name, source)]['theta'])
      values[source].append(stats['mae'] if stats else np.nan)
  positions = np.arange(len(names))
  width = 0.22
  for offset, source in zip((-width / 2 - 0.015, width / 2 + 0.015), SOURCES):
    bar_axis.bar(positions + offset, values[source], width=width, color=SERIES[source],
                 label=SOURCE_NAMES[source], edgecolor='white', linewidth=1)
  bar_axis.set_xticks(positions, names, fontsize=7.5)
  bar_axis.set_ylabel('θ ortalama mutlak hata (°)')
  bar_axis.set_title('Görünüşe göre θ hatası', loc='left', fontsize=10, color=INK)
  bar_axis.legend(loc='upper left', frameon=False, fontsize=8)

  for axis in (series_axis, bar_axis):
    axis.grid(axis='y', color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
      axis.spines[side].set_visible(False)
    axis.tick_params(length=0)
  figure.tight_layout()
  path.parent.mkdir(parents=True, exist_ok=True)
  figure.savefig(path, facecolor='white')
  plt.close(figure)


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--root', default='data/raw/rehab24_6')
  parser.add_argument('--mediapipe-dir', default='data/processed/rehab24_6/mediapipe')
  parser.add_argument('--report', default='out/rehab24_6_results.md')
  parser.add_argument('--rows', default='data/processed/rehab24_6/repetitions.csv')
  parser.add_argument('--example', default='PM_000', help='Video shown in the chart')
  args = parser.parse_args(argv)

  warnings.filterwarnings('ignore', category=RuntimeWarning)   # all-NaN frames are expected
  result = analyse(Path(args.root), Path(args.mediapipe_dir))
  rows_path = Path(args.rows)
  rows_path.parent.mkdir(parents=True, exist_ok=True)
  with open(rows_path, 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(result['rows'][0]))
    writer.writeheader()
    writer.writerows(result['rows'])

  report_path = Path(args.report)
  chart_path = report_path.with_name(report_path.stem.replace('_results', '') + '_check.png')
  classification = write_report(result, report_path, chart_path.name)
  if (args.example, 'Camera17') in result['series']:
    plot(result, chart_path, args.example, 'Camera17')
  for name, (n, default, tuned, plane) in classification.items():
    plane_text = (f' | + plane acc {plane["accuracy"]:.2f} kappa {plane["kappa"]:.2f}'
                  if plane else '')
    print(f'{name}: n={n} proposal acc {default["accuracy"]:.2f} | LOSO acc '
          f'{tuned["accuracy"]:.2f} kappa {tuned["kappa"]:.2f}{plane_text}')
  if result['missing']:
    print(f'Missing MediaPipe output for {len(result["missing"])} videos')
  print(f'Report: {report_path}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
