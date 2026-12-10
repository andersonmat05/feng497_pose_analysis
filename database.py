"""Session database (SQLite): prescriptions, sessions and per-repetition metrics.

As in the proposal, only metrics are stored, never video or landmarks, and
patients are identified by a pseudonymous code (e.g. "H-014") chosen by the
therapist; no names. Tables:

  patients       code, note
  prescriptions  exercise, arm, target angle, sets × repetitions, calibration
                 repetitions and the person's stored reference (JSON)
  sessions       one row per set performed
  repetitions    verdict, score, errors and features of every repetition
"""
from datetime import datetime
import json
import math
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
  code TEXT PRIMARY KEY,
  note TEXT DEFAULT '',
  created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prescriptions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  patient TEXT NOT NULL REFERENCES patients(code),
  exercise TEXT NOT NULL CHECK (exercise IN ('flexion', 'abduction', 'extension')),
  arm TEXT NOT NULL CHECK (arm IN ('left', 'right')),
  target_angle REAL,
  sets INTEGER NOT NULL DEFAULT 3,
  repetitions INTEGER NOT NULL DEFAULT 10,
  calibration_reps INTEGER NOT NULL DEFAULT 3,
  reference TEXT,
  active INTEGER NOT NULL DEFAULT 1,
  created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  prescription INTEGER NOT NULL REFERENCES prescriptions(id),
  set_number INTEGER NOT NULL DEFAULT 1,
  started TEXT NOT NULL,
  ended TEXT
);
CREATE TABLE IF NOT EXISTS repetitions (
  session INTEGER NOT NULL REFERENCES sessions(id),
  number INTEGER NOT NULL,
  calibration INTEGER NOT NULL DEFAULT 0,
  correct INTEGER,
  score REAL,
  errors TEXT NOT NULL DEFAULT '',
  peak_angle REAL, rom REAL, duration_s REAL, trunk_lean_change REAL,
  shoulder_elevation REAL, elbow_min REAL,
  PRIMARY KEY (session, number)
);
"""
FEATURES = ('peak_angle', 'rom', 'duration_s', 'trunk_lean_change', 'shoulder_elevation',
            'elbow_min')


def _now():
  return datetime.now().isoformat(timespec='seconds')


def _number(value):
  return None if value is None or (isinstance(value, float) and not math.isfinite(value)) \
      else float(value)


class Database:
  def __init__(self, path='rehab.db'):
    self.connection = sqlite3.connect(str(path))
    self.connection.row_factory = sqlite3.Row
    self.connection.execute('PRAGMA foreign_keys = ON')
    self.connection.executescript(SCHEMA)

  def close(self):
    self.connection.close()

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()

  # patients and prescriptions -------------------------------------------------

  def add_patient(self, code, note=''):
    code = code.strip()
    if not code:
      raise ValueError('patient code is empty')
    with self.connection:
      self.connection.execute('INSERT OR IGNORE INTO patients (code, note, created) '
                              'VALUES (?, ?, ?)', (code, note, _now()))
    return code

  def patients(self):
    return [row['code'] for row in self.connection.execute('SELECT code FROM patients ORDER BY code')]

  def prescribe(self, patient, exercise, arm, target_angle=None, sets=3, repetitions=10,
                calibration_reps=3):
    """New prescription; an earlier active one for the same exercise and arm is closed."""
    with self.connection:
      self.connection.execute('UPDATE prescriptions SET active = 0 WHERE patient = ? AND '
                              'exercise = ? AND arm = ?', (patient, exercise, arm))
      cursor = self.connection.execute(
          'INSERT INTO prescriptions (patient, exercise, arm, target_angle, sets, repetitions, '
          'calibration_reps, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
          (patient, exercise, arm, _number(target_angle), int(sets), int(repetitions),
           int(calibration_reps), _now()))
    return cursor.lastrowid

  def prescriptions(self, patient, active_only=True):
    query = 'SELECT * FROM prescriptions WHERE patient = ?'
    if active_only:
      query += ' AND active = 1'
    rows = self.connection.execute(query + ' ORDER BY id', (patient,)).fetchall()
    return [self._prescription(row) for row in rows]

  def prescription(self, prescription_id):
    row = self.connection.execute('SELECT * FROM prescriptions WHERE id = ?',
                                  (prescription_id,)).fetchone()
    return self._prescription(row) if row else None

  @staticmethod
  def _prescription(row):
    item = dict(row)
    if item['reference']:
      # JSON has no NaN: missing values were stored as null.
      item['reference'] = {k: float('nan') if v is None else v
                           for k, v in json.loads(item['reference']).items()}
    else:
      item['reference'] = None
    return item

  def save_reference(self, prescription_id, reference):
    """Keep the person's calibrated reference so later sessions need no calibration."""
    clean = {k: _number(v) for k, v in reference.items()}
    with self.connection:
      self.connection.execute('UPDATE prescriptions SET reference = ? WHERE id = ?',
                              (json.dumps(clean), prescription_id))

  def clear_reference(self, prescription_id):
    with self.connection:
      self.connection.execute('UPDATE prescriptions SET reference = NULL WHERE id = ?',
                              (prescription_id,))

  # sessions ----------------------------------------------------------------------

  def save_session(self, prescription_id, results, set_number=1, started=None):
    """Store one performed set: ``results`` are exercise_session.RepetitionResult objects."""
    with self.connection:
      cursor = self.connection.execute(
          'INSERT INTO sessions (prescription, set_number, started, ended) VALUES (?, ?, ?, ?)',
          (prescription_id, set_number, started or _now(), _now()))
      session_id = cursor.lastrowid
      for result in results:
        self.connection.execute(
            'INSERT INTO repetitions (session, number, calibration, correct, score, errors, '
            + ', '.join(FEATURES) + ') VALUES (?, ?, ?, ?, ?, ?' + ', ?' * len(FEATURES) + ')',
            (session_id, result.number, int(result.correct is None),
             None if result.correct is None else int(result.correct), _number(result.score),
             ';'.join(result.errors))
            + tuple(_number(result.features.get(key)) for key in FEATURES))
    return session_id

  def history(self, patient, exercise=None):
    """One row per set: date, exercise, arm, counts, correct rate, mean score and peak angle."""
    query = """
      SELECT s.id AS session, s.started, s.set_number, p.exercise, p.arm, p.target_angle,
             COUNT(r.number) AS repetitions,
             SUM(r.calibration) AS calibration,
             SUM(CASE WHEN r.correct = 1 THEN 1 ELSE 0 END) AS correct,
             SUM(CASE WHEN r.correct IS NOT NULL THEN 1 ELSE 0 END) AS judged,
             AVG(r.score) AS mean_score,
             AVG(r.peak_angle) AS mean_peak,
             MAX(r.peak_angle) AS max_peak,
             GROUP_CONCAT(NULLIF(r.errors, ''), ';') AS errors
      FROM sessions s JOIN prescriptions p ON p.id = s.prescription
      LEFT JOIN repetitions r ON r.session = s.id
      WHERE p.patient = ?""" + (' AND p.exercise = ?' if exercise else '') + """
      GROUP BY s.id ORDER BY s.started, s.id"""
    rows = self.connection.execute(query, (patient, exercise) if exercise else (patient,))
    history = []
    for row in rows:
      item = dict(row)
      counts = {}
      for error in (item.pop('errors') or '').split(';'):
        if error:
          counts[error] = counts.get(error, 0) + 1
      item['errors'] = counts
      item['correct_rate'] = item['correct'] / item['judged'] if item['judged'] else None
      history.append(item)
    return history


def progress_chart(history, path, title='', target=None):
  """Save a progress chart (peak angle and correct rate per set) as a PNG file."""
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  sets = [h for h in history if h['repetitions']]
  fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, dpi=120,
                                    gridspec_kw={'height_ratios': [1.6, 1]})
  x = list(range(1, len(sets) + 1))
  ink, blue, green = '#191919', '#257de0', '#2a9d55'
  top.plot(x, [h['mean_peak'] for h in sets], color=blue, linewidth=2, marker='o', markersize=5,
           label='Ortalama tepe açısı')
  top.plot(x, [h['max_peak'] for h in sets], color=blue, linewidth=1, linestyle='--',
           label='En yüksek')
  if target is not None:
    top.axhline(target, color='#888888', linewidth=1)
    top.text(x[-1] if x else 1, target, ' hedef', va='bottom', ha='right', color='#555555',
             fontsize=8)
  top.set_ylabel('Açı (°)')
  top.legend(frameon=False, fontsize=8, loc='lower right')
  rates = [100 * h['correct_rate'] if h['correct_rate'] is not None else float('nan') for h in sets]
  bottom.bar(x, rates, color=green, width=0.5)
  bottom.set_ylim(0, 100)
  bottom.set_ylabel('Doğru (%)')
  bottom.set_xlabel('Set')
  for axis in (top, bottom):
    axis.spines[['top', 'right']].set_visible(False)
    axis.tick_params(colors=ink, labelsize=8)
    axis.grid(axis='y', color='#e6e6e6', linewidth=0.6)
    axis.set_axisbelow(True)
  if x:
    bottom.set_xticks(x)
  if title:
    top.set_title(title, fontsize=10, color=ink, loc='left')
  fig.tight_layout()
  fig.savefig(path)
  plt.close(fig)
  return path
