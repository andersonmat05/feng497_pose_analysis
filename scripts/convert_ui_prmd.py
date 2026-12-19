"""Convert UI-PRMD Kinect recordings to the common landmark CSV format.

Usage:
  .venv/bin/python scripts/convert_ui_prmd.py [--root data/raw/ui_prmd]
      [--out data/processed/ui_prmd] [--movements 7 8 9 10] [--check-only]

Writes one <movement>_<subject>_<episode>[_inc].csv per repetition plus an
index.csv, and prints sanity checks (handedness, shoulder width, first-frame
shoulder angles) so the axis mapping can be verified on real data.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import ui_prmd  # noqa: E402
from datasets.common import INDEX, check_handedness, save_landmark_csv  # noqa: E402
from pose_processing import get_pose_rotations  # noqa: E402


def sanity(skeleton):
  frame = skeleton.points[0]
  shoulder_width = float(np.linalg.norm(frame[INDEX['left_shoulder']]
                                        - frame[INDEX['right_shoulder']]))
  upper_arm = np.linalg.norm(skeleton.points[:, INDEX['left_elbow']]
                             - skeleton.points[:, INDEX['left_shoulder']], axis=1)
  rotations = get_pose_rotations(skeleton.landmarks(0))
  return {'handedness': check_handedness(skeleton), 'shoulder_width_m': shoulder_width,
          'upper_arm_std_mm': float(np.nanstd(upper_arm) * 1000),
          'l_sh_yaw0': rotations['l_sh'][0], 'r_sh_yaw0': rotations['r_sh'][0]}


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--root', default='data/raw/ui_prmd')
  parser.add_argument('--out', default='data/processed/ui_prmd')
  parser.add_argument('--movements', type=int, nargs='*', default=list(ui_prmd.SHOULDER_MOVEMENTS))
  parser.add_argument('--euler-order', default='zyx')
  parser.add_argument('--check-only', action='store_true',
                      help='Only print sanity checks for a few files; write nothing.')
  args = parser.parse_args(argv)

  recordings = [r for r in ui_prmd.find_recordings(args.root)
                if r.movement in args.movements and r.episode is not None]
  if not recordings:
    print(f'No segmented Kinect recordings found under {args.root}')
    return 1
  print(f'{len(recordings)} recordings '
        f'({sum(r.correct for r in recordings)} correct, '
        f'{sum(not r.correct for r in recordings)} incorrect), '
        f'{sum(r.angles_path is None for r in recordings)} without angle files')

  if args.check_only:
    for recording in recordings[:: max(1, len(recordings) // 8)]:
      checks = sanity(ui_prmd.load_recording(recording, args.euler_order))
      print(recording.positions_path.name,
            ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}'
                     for k, v in checks.items()))
    return 0

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  rows = []
  for number, recording in enumerate(recordings, start=1):
    skeleton = ui_prmd.load_recording(recording, args.euler_order)
    name = (f'm{recording.movement:02d}_s{recording.subject:02d}_e{recording.episode:02d}'
            f'{"" if recording.correct else "_inc"}.csv')
    save_landmark_csv(skeleton, out / name)
    rows.append({**skeleton.meta, 'frames': len(skeleton), 'fps': skeleton.fps,
                 'csv': str(out / name)})
    if number % 50 == 0:
      print(f'  {number}/{len(recordings)}')
  with open(out / 'index.csv', 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  print(f'Wrote {len(rows)} files and {out / "index.csv"}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
