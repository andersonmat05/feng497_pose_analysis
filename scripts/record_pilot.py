"""Guided recording of a pilot / experiment session, one video per protocol block.

  .venv/bin/python scripts/record_pilot.py P01 --camera 0 --out recordings/P01

The window shows the camera with the current block (exercise, arm, view),
the instruction for the current repetition and a 2 s up / 2 s down pacing
bar. The saved videos have no overlay, only the camera image, at the
camera's resolution (set 1280×720, 30 fps as in the protocol).

Keys:  space  start / stop recording the block (stopping moves to the next block)
       n / →  next repetition's instruction      p / ←  previous one
       b      back to the previous block (to record it again)
       q      quit (a recording in progress is saved first)

Files are named <participant>_B<nn>_<exercise>_<arm>_<view>.mp4, which
``scripts/pilot.py label`` reads to find the instructed labels.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pilot import (ARM_NAMES, EXERCISE_NAMES, INSTRUCTIONS, VIEW_NAMES,  # noqa: E402
                   make_protocol)

PACE_SECONDS = 2.0


class Recorder:
  """Session state and video writing, separate from the window so it can be tested."""

  def __init__(self, participant, out_dir, fps=30.0, start_block=1, writer_factory=None):
    self.blocks = make_protocol(participant)
    self.out_dir = Path(out_dir)
    self.fps = fps
    self.block_index = max(0, min(len(self.blocks) - 1, start_block - 1))
    self.rep_index = 0
    self.writer = None
    self.path = None
    self.started = None
    self.saved = []
    self.writer_factory = writer_factory or _opencv_writer
    self.finished = False

  @property
  def block(self):
    return self.blocks[self.block_index]

  @property
  def recording(self):
    return self.writer is not None

  def toggle(self, frame_size):
    if self.recording:
      self.stop()
      if self.block_index == len(self.blocks) - 1:
        self.finished = True
      else:
        self.block_index += 1
      self.rep_index = 0
    else:
      self.out_dir.mkdir(parents=True, exist_ok=True)
      self.path = self.out_dir / f'{self.block.name}.mp4'
      self.writer = self.writer_factory(self.path, self.fps, frame_size)
      self.started = time.monotonic()
      self.rep_index = 0

  def stop(self):
    if self.writer is not None:
      self.writer.release()
      self.saved.append(self.path)
      self.writer = None

  def write(self, frame):
    if self.writer is not None:
      self.writer.write(frame)

  def next_rep(self, step=1):
    self.rep_index = max(0, min(len(self.block.instructions) - 1, self.rep_index + step))

  def previous_block(self):
    if not self.recording and self.block_index > 0:
      self.block_index -= 1
      self.rep_index = 0

  def status_lines(self):
    block = self.block
    label = block.instructions[self.rep_index]
    lines = [f'Blok {block.number}/{len(self.blocks)}: {EXERCISE_NAMES[block.exercise]}, '
             f'{ARM_NAMES[block.arm]}',
             f'Görünüş: {VIEW_NAMES[block.view]}',
             f'Tekrar {self.rep_index + 1}/{len(block.instructions)}: {INSTRUCTIONS[label]}']
    if self.recording:
      lines.append(f'● KAYIT {time.monotonic() - self.started:5.1f} s   → {self.path.name}')
    else:
      lines.append('Kayda başlamak için boşluk tuşu')
    return lines, label


def _opencv_writer(path, fps, frame_size):
  import cv2
  writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, frame_size)
  if not writer.isOpened():
    raise OSError(f'cannot write {path}')
  return writer


def draw_status(frame_bgr, recorder, now):
  """Overlay for the operator's window only (RGB image returned)."""
  from PIL import Image, ImageDraw
  from exercise_session import _font
  import cv2
  image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
  draw = ImageDraw.Draw(image)
  size = max(14, image.height // 26)
  font = _font(size)
  lines, label = recorder.status_lines()
  height = int(size * 1.35) * len(lines) + size
  draw.rectangle([0, 0, image.width, height], fill=(25, 25, 25))
  for i, line in enumerate(lines):
    colour = (255, 80, 80) if line.startswith('●') else (255, 255, 255)
    draw.text((size // 2, size // 2 + i * int(size * 1.35)), line, font=font, fill=colour)
  if recorder.recording and label != 'excessive_speed':
    phase = (now % (2 * PACE_SECONDS)) / PACE_SECONDS
    up = phase < 1.0
    progress = phase if up else phase - 1.0
    bar_top = image.height - 2 * size
    draw.rectangle([0, bar_top, image.width, image.height], fill=(25, 25, 25))
    draw.rectangle([0, bar_top, int(image.width * progress), image.height],
                   fill=(40, 150, 70) if up else (60, 90, 170))
    draw.text((size // 2, bar_top + size // 3), 'YUKARI' if up else 'AŞAĞI', font=font,
              fill=(255, 255, 255))
  return np.asarray(image)


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('participant')
  parser.add_argument('--camera', default='0', help='Camera index (or a video file to try it)')
  parser.add_argument('--out', default=None, help='Defaults to recordings/<participant>')
  parser.add_argument('--start-block', type=int, default=1)
  args = parser.parse_args(argv)
  import cv2
  from pose_view import VideoPreview
  source = int(args.camera) if args.camera.isdigit() else args.camera
  cap = cv2.VideoCapture(source)
  cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
  cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
  cap.set(cv2.CAP_PROP_FPS, 30)
  if not cap.isOpened():
    print(f'Cannot open camera {args.camera}')
    return 1
  fps = cap.get(cv2.CAP_PROP_FPS)
  recorder = Recorder(args.participant, args.out or f'recordings/{args.participant}',
                      fps if fps and fps > 1 else 30.0, args.start_block)
  preview = None
  pending = []
  frame_size = None
  try:
    while not recorder.finished:
      ok, frame = cap.read()
      if not ok:
        break
      frame_size = (frame.shape[1], frame.shape[0])
      for key in pending:
        if key == 'space':
          recorder.toggle(frame_size)
        elif key == 'next':
          recorder.next_rep(1)
        elif key == 'prev':
          recorder.next_rep(-1)
        elif key == 'block':
          recorder.previous_block()
      pending.clear()
      recorder.write(frame)
      shown = draw_status(frame, recorder, time.monotonic())
      if preview is None:
        preview = VideoPreview(shown.shape[1], shown.shape[0])
        for sequence, name in (('<space>', 'space'), ('<KeyPress-n>', 'next'),
                               ('<Right>', 'next'), ('<KeyPress-p>', 'prev'),
                               ('<Left>', 'prev'), ('<KeyPress-b>', 'block')):
          preview.root.bind_all(sequence, lambda _e, n=name: pending.append(n))
      if not preview.show(shown):
        break
  finally:
    recorder.stop()
    cap.release()
    if preview is not None:
      preview.close()
  for path in recorder.saved:
    print(f'saved {path}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
