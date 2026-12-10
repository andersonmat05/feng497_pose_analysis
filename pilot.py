"""Pilot and main experiment: protocol, automatic labelling and analysis helpers.

Follows the proposal's Experimental Design:

* 3 exercises × 2 arms × 3 views = 18 blocks per participant; each block has
  5 correct repetitions and 5 instructed errors, one per Table 3 error type
  (180 repetitions, about 45 minutes).
* The order of exercises and views is randomised per participant (seeded by
  the participant ID, so the sheet can be printed again). Both arms of the
  same exercise and view follow each other to save set-up time.
* Within a block the 5 correct repetitions come first: they can serve as the
  person's reference (``personal.py``). The 5 errors follow in random order.
* One video per block, named ``<participant>_B<block>_<exercise>_<arm>_<view>``
  so the label of every repetition can be found again from the file name.

``label_block`` finds the repetitions in a block video's landmarks and gives
them the instructed labels in order. Blocks where the count is not 10 are
marked for review; two team members confirm every label on the video, as the
proposal requires.
"""
from dataclasses import dataclass
import random
import re

import numpy as np

from datasets.common import drop_depth
from features import arm_elevation
from repetitions import COUNTER_SETTINGS, segment_repetitions

EXERCISES = ('flexion', 'abduction', 'extension')
ARMS = ('right', 'left')
VIEWS = ('frontal', 'oblique', 'lateral')
REFERENCE_VIEW = {'flexion': 'lateral', 'abduction': 'frontal', 'extension': 'lateral'}
ERROR_TYPES = ('incomplete_range', 'trunk_lean', 'shoulder_elevation', 'elbow_flexion',
               'excessive_speed')
CORRECT = 'correct'
CORRECT_PER_BLOCK = 5

EXERCISE_NAMES = {'flexion': 'Fleksiyon (öne kaldırma)', 'abduction': 'Abdüksiyon (yana kaldırma)',
                  'extension': 'Ekstansiyon (geriye kaldırma)'}
ARM_NAMES = {'right': 'sağ kol', 'left': 'sol kol'}
VIEW_NAMES = {'frontal': 'önden (0°, kameraya dönük)',
              'oblique': 'çapraz (45°, çalışan kol kameraya yakın)',
              'lateral': 'yandan (90°, çalışan kol kameraya dönük)'}
# Table 3, "Instruction to the participant".
INSTRUCTIONS = {
    CORRECT: 'Kolu düz tutarak tam açıklıkta kaldır; 2 sn yukarı, 2 sn aşağı; gövde dik',
    'incomplete_range': 'Hareketin yaklaşık yarısında dur',
    'trunk_lean': 'Kolu kaldırırken gövdeni eğ',
    'shoulder_elevation': 'Kolu kaldırırken omzunu kulağına doğru kaldır',
    'elbow_flexion': 'Hareket sırasında dirseğini bük',
    'excessive_speed': 'Hareketi olabildiğince hızlı yap',
}
_NAME = re.compile(r'^(?P<participant>[A-Za-z0-9]+)_B(?P<block>\d+)_(?P<exercise>[a-z]+)_'
                   r'(?P<arm>left|right)_(?P<view>[a-z]+)$')


@dataclass(frozen=True)
class Block:
  participant: str
  number: int
  exercise: str
  arm: str
  view: str
  instructions: tuple          # one label per repetition, in order

  @property
  def name(self):
    return f'{self.participant}_B{self.number:02d}_{self.exercise}_{self.arm}_{self.view}'

  @property
  def reference_view(self):
    return REFERENCE_VIEW[self.exercise] == self.view


def make_protocol(participant, seed=None):
  """The 18 blocks for one participant, in recording order."""
  rng = random.Random(f'{participant}-{seed}' if seed is not None else participant)
  blocks = []
  exercises = list(EXERCISES)
  rng.shuffle(exercises)
  for exercise in exercises:
    views = list(VIEWS)
    rng.shuffle(views)
    for view in views:
      arms = list(ARMS)
      rng.shuffle(arms)
      for arm in arms:
        errors = list(ERROR_TYPES)
        rng.shuffle(errors)
        blocks.append(Block(participant, len(blocks) + 1, exercise, arm, view,
                            (CORRECT,) * CORRECT_PER_BLOCK + tuple(errors)))
  return blocks


def parse_block_name(name, protocol):
  """Find the Block of a video/CSV stem such as ``P01_B03_abduction_right_frontal``."""
  match = _NAME.match(name)
  if not match:
    return None
  number = int(match['block'])
  for block in protocol:
    if block.number == number:
      if (block.exercise, block.arm, block.view) != (match['exercise'], match['arm'],
                                                     match['view']):
        raise ValueError(f'{name} does not match block {number} of the protocol ({block.name})')
      return block
  return None


def protocol_rows(blocks):
  for block in blocks:
    for number, label in enumerate(block.instructions, start=1):
      yield {'participant': block.participant, 'block': block.number, 'file': block.name,
             'exercise': block.exercise, 'arm': block.arm, 'view': block.view,
             'repetition': number, 'label': label}


def instruction_sheet(blocks):
  """Markdown sheet for the person running the session."""
  participant = blocks[0].participant
  lines = [f'# Kayıt protokolü: {participant}', '',
           'Kamera omuz yüksekliğinde, 2.5 m uzakta, 1280×720 / 30 fps. Her blok ayrı bir video; '
           'dosya adını aşağıdaki gibi ver. Her tekrar kollar yanda, dik duruşla başlar. Bloklar '
           'arasında 30 sn dinlenme.', '']
  for block in blocks:
    lines += [f'## Blok {block.number}/{len(blocks)}: {EXERCISE_NAMES[block.exercise]}, '
              f'{ARM_NAMES[block.arm]}, {VIEW_NAMES[block.view]}', '',
              f'Dosya: `{block.name}.mp4`', '']
    for number, label in enumerate(block.instructions, start=1):
      lines.append(f'{number}. {INSTRUCTIONS[label]}')
    lines.append('')
  return '\n'.join(lines)


def label_block(block, world, image, expected=None):
  """Find the repetitions of one block and label them in the instructed order.

  ``world`` and ``image`` are the block video's skeletons. Returns a list of
  dicts with frames, the instructed label and ``status``: 'ok' when exactly
  the expected number of repetitions was found, otherwise 'review' (labels
  are still given in order, and extra repetitions get no label).
  """
  expected = expected or len(block.instructions)
  signal = arm_elevation(drop_depth(image), block.arm)
  found = segment_repetitions(signal, image.fps, **COUNTER_SETTINGS.get(block.exercise, {}))
  status = 'ok' if len(found) == expected else 'review'
  rows = []
  for index, repetition in enumerate(found):
    label = block.instructions[index] if index < len(block.instructions) else ''
    rows.append({'participant': block.participant, 'block': block.number, 'file': block.name,
                 'exercise': block.exercise, 'arm': block.arm, 'view': block.view,
                 'repetition': index + 1, 'label': label, 'start_frame': repetition.start,
                 'end_frame': repetition.end, 'found': len(found), 'status': status,
                 'reviewer_1': '', 'reviewer_2': ''})
  return rows


def icc_1_1(groups):
  """One-way random-effects ICC(1,1) for repeated measurements of each subject.

  ``groups`` is a list of equal-length lists (one per subject). Used for the
  repeatability of the peak angle over the five correct repetitions.
  """
  data = np.array([g for g in groups if len(g) == len(groups[0])], dtype=float)
  if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 2:
    return float('nan')
  n, k = data.shape
  grand = data.mean()
  ms_between = k * np.sum((data.mean(axis=1) - grand) ** 2) / (n - 1)
  ms_within = np.sum((data - data.mean(axis=1, keepdims=True)) ** 2) / (n * (k - 1))
  denominator = ms_between + (k - 1) * ms_within
  return float((ms_between - ms_within) / denominator) if denominator else float('nan')
