"""Convert IRDS RawData repetitions to the common landmark CSV format.

Usage:
  .venv/bin/python scripts/convert_irds.py [--root data/raw/irds] [--out data/processed/irds]
      [--gestures 2 3 4 5 6] [--positions stand]

Labels 3 (unusable) and the partial patient 217 are skipped, as in the paper.
Writes one CSV per repetition and index.csv (including the measured moving arm).
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import irds  # noqa: E402
from datasets.common import check_handedness, save_landmark_csv  # noqa: E402

EXCLUDED_SUBJECTS = (217,)


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--root', default='data/raw/irds')
  parser.add_argument('--out', default='data/processed/irds')
  parser.add_argument('--gestures', type=int, nargs='*', default=[2, 3, 4, 5, 6])
  parser.add_argument('--positions', nargs='*', default=['stand'])
  args = parser.parse_args(argv)

  recordings = [r for r in irds.find_recordings(args.root)
                if r.gesture in args.gestures and r.position in args.positions
                and r.label in (1, 2) and r.subject not in EXCLUDED_SUBJECTS]
  if not recordings:
    print(f'No IRDS RawData files found under {args.root}')
    return 1
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  rows, arm_by_gesture, bad_handedness = [], Counter(), 0
  for recording in recordings:
    skeleton = irds.load_recording(recording)
    handedness = check_handedness(skeleton)
    if handedness is not None and handedness < 0:
      bad_handedness += 1
    arm_by_gesture[(recording.gesture, skeleton.meta['arm'])] += 1
    path = out / recording.path.name.replace('.txt', '.csv')
    save_landmark_csv(skeleton, path)
    rows.append({**skeleton.meta, 'frames': len(skeleton), 'fps': skeleton.fps,
                 'handedness': None if handedness is None else round(handedness, 3),
                 'csv': str(path)})
  with open(out / 'index.csv', 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  print(f'Wrote {len(rows)} repetitions to {out}')
  print('Moving arm per gesture:', dict(sorted(arm_by_gesture.items())))
  print(f'Files with negative handedness: {bad_handedness}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
