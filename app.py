"""Therapist and patient screens (proposal: Interface & database).

  .venv/bin/python app.py [--db rehab.db] [--model pose_landmarker_heavy.task]

Therapist tab: add a patient by pseudonymous code, write a prescription
(exercise, arm, target angle or calibration, sets × repetitions), see the
progress chart. Patient tab: choose the patient and a prescription, start
the sets (the live feedback window of pose_analysis.py opens for each set),
see the history. Everything is stored in SQLite (database.py), metrics only.

The window code is kept thin; the steps it calls (``prescription_label``,
``history_rows``, ``run_set``) are plain functions and are tested.
"""
import argparse
import math
from pathlib import Path
import tempfile

from database import Database, progress_chart

EXERCISE_TR = {'flexion': 'Fleksiyon', 'abduction': 'Abdüksiyon', 'extension': 'Ekstansiyon'}
ARM_TR = {'right': 'sağ kol', 'left': 'sol kol'}
ERROR_TR = {'incomplete_range': 'eksik açı', 'trunk_lean': 'gövde eğimi',
            'shoulder_elevation': 'omuz kaldırma', 'elbow_flexion': 'dirsek bükme',
            'excessive_speed': 'çok hızlı', 'wrong_plane': 'yanlış düzlem'}


def prescription_label(p):
  if p['reference']:
    mode = 'kişisel referans kayıtlı'
  elif p['target_angle'] is not None:
    mode = f"hedef {p['target_angle']:.0f}°"
  else:
    mode = f"ilk {p['calibration_reps']} tekrar kalibrasyon"
  return (f"#{p['id']} {EXERCISE_TR[p['exercise']]}, {ARM_TR[p['arm']]}, {mode} "
          f"({p['sets']}×{p['repetitions']})")


def history_rows(history):
  rows = []
  for h in history:
    rate = '' if h['correct_rate'] is None else f"%{100 * h['correct_rate']:.0f}"
    peak = '' if h['mean_peak'] is None else f"{h['mean_peak']:.0f}°"
    score = '' if h['mean_score'] is None else f"{h['mean_score']:.0f}"
    errors = ', '.join(f'{ERROR_TR.get(k, k)} {v}' for k, v in
                       sorted(h['errors'].items(), key=lambda kv: -kv[1]))
    rows.append([h['started'][:16].replace('T', ' '), EXERCISE_TR[h['exercise']],
                 ARM_TR[h['arm']], h['set_number'], h['repetitions'], rate, peak, score, errors])
  return rows


HISTORY_HEADINGS = ['Tarih', 'Hareket', 'Kol', 'Set', 'Tekrar', 'Doğru', 'Ort. tepe', 'Puan',
                    'Hatalar']


def run_set(db, prescription, model, video_source, set_number=1, runner=None, delegate=None):
  """Run one set with live feedback and store it. Returns the stored session summary.

  Uses the stored personal reference if there is one, else the therapist's
  target angle, else calibration (whose result is then stored as the
  reference for the next sets and sessions).
  """
  if runner is None:
    from pose_analysis import run as runner
  kwargs = {'exercise': prescription['exercise'], 'arm': prescription['arm'],
            'max_repetitions': prescription['repetitions']}
  if prescription['reference']:
    kwargs['reference'] = prescription['reference']
  elif prescription['target_angle'] is not None:
    kwargs['target'] = prescription['target_angle']
  else:
    kwargs['calibration_reps'] = prescription['calibration_reps']
  args = (model, video_source) + ((delegate,) if delegate is not None else ())
  session = runner(*args, **kwargs)
  if session is None or not session.results:
    return None
  db.save_session(prescription['id'], session.results, set_number)
  if not prescription['reference'] and prescription['target_angle'] is None \
      and session.reference is not None:
    db.save_reference(prescription['id'], session.reference)
  return session.summary()


def summary_text(summary):
  if summary is None:
    return 'Tekrar bulunamadı.'
  text = (f"{summary['judged']} tekrar değerlendirildi, {summary['correct']} doğru"
          + (f", ortalama puan {summary['mean_score']:.0f}"
             if math.isfinite(summary['mean_score']) else ''))
  if summary['calibration']:
    text += f" ({summary['calibration']} kalibrasyon tekrarı)"
  if summary['errors']:
    text += '\nHatalar: ' + ', '.join(f'{ERROR_TR.get(k, k)} {v}'
                                      for k, v in summary['errors'].items())
  return text


def build_layout(sg):
  exercises = list(EXERCISE_TR.values())
  therapist = [
      [sg.Text('Hasta kodu (isim yazmayın):'), sg.Input(key='-CODE-', size=(12, 1)),
       sg.Button('Ekle', key='-ADD-')],
      [sg.Listbox([], key='-PATIENTS-', size=(16, 6), enable_events=True),
       sg.Column([
           [sg.Text('Hareket'), sg.Combo(exercises, default_value=exercises[1], key='-EX-',
                                         readonly=True)],
           [sg.Text('Kol'), sg.Combo(['sağ kol', 'sol kol'], default_value='sağ kol', key='-ARM-',
                                     readonly=True)],
           [sg.Text('Hedef açı (°, boş = kalibrasyon)'), sg.Input(key='-TARGET-', size=(6, 1))],
           [sg.Text('Set'), sg.Spin(list(range(1, 11)), initial_value=3, key='-SETS-', size=3),
            sg.Text('Tekrar'), sg.Spin(list(range(1, 31)), initial_value=10, key='-REPS-', size=3),
            sg.Text('Kalibrasyon tekrarı'),
            sg.Spin(list(range(1, 6)), initial_value=3, key='-CAL-', size=3)],
           [sg.Button('Reçeteyi kaydet', key='-PRESCRIBE-')],
       ])],
      [sg.Listbox([], key='-PRESCRIPTIONS-', size=(70, 4))],
      [sg.Button('İlerleme grafiği', key='-CHART-BTN-'),
       sg.Button('Yeniden kalibre et', key='-RECAL-')],
      [sg.Image(key='-CHART-')],
  ]
  patient = [
      [sg.Text('Hasta'), sg.Combo([], key='-P-PATIENT-', enable_events=True, readonly=True,
                                  size=(14, 1))],
      [sg.Listbox([], key='-P-PRESCRIPTIONS-', size=(70, 4))],
      [sg.Text('Kamera (0, 1, ...) veya video dosyası'), sg.Input('0', key='-SOURCE-', size=(30, 1)),
       sg.Button('Başla', key='-START-')],
      [sg.Text('', key='-RESULT-', size=(80, 3))],
      [sg.Table([], headings=HISTORY_HEADINGS, key='-HISTORY-', num_rows=10,
                auto_size_columns=False, col_widths=[14, 10, 7, 4, 6, 6, 8, 5, 30])],
  ]
  return [[sg.TabGroup([[sg.Tab('Terapist', therapist), sg.Tab('Hasta', patient)]])],
          [sg.Button('Kapat', key='-CLOSE-')]]


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--db', default='rehab.db')
  parser.add_argument('--model', default=None)
  args = parser.parse_args(argv)
  import PySimpleGUI as sg
  if args.model is None:
    from huggingface_hub import hf_hub_download
    from pose_analysis import MODEL_FILENAME, MODEL_REPO
    args.model = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME)
  db = Database(args.db)
  exercise_of = {v: k for k, v in EXERCISE_TR.items()}
  arm_of = {v: k for k, v in ARM_TR.items()}
  chart_path = Path(tempfile.gettempdir()) / 'feng497_progress.png'
  window = sg.Window('Omuz rehabilitasyonu', build_layout(sg), finalize=True)

  def refresh(patient=None):
    patients = db.patients()
    window['-PATIENTS-'].update(patients)
    window['-P-PATIENT-'].update(values=patients, value=patient or '')
    if patient:
      labels = [prescription_label(p) for p in db.prescriptions(patient)]
      window['-PRESCRIPTIONS-'].update(labels)
      window['-P-PRESCRIPTIONS-'].update(labels)
      window['-HISTORY-'].update(history_rows(db.history(patient)))

  def selected_prescription(key, patient):
    chosen = window[key].get()
    if not chosen or not patient:
      return None
    number = int(chosen[0].split()[0][1:])
    return db.prescription(number)

  refresh()
  current = None
  while True:
    event, values = window.read()
    if event in (sg.WIN_CLOSED, '-CLOSE-'):
      break
    try:
      if event == '-ADD-':
        current = db.add_patient(values['-CODE-'])
        refresh(current)
      elif event == '-PATIENTS-' and values['-PATIENTS-']:
        current = values['-PATIENTS-'][0]
        refresh(current)
      elif event == '-P-PATIENT-':
        current = values['-P-PATIENT-']
        refresh(current)
      elif event == '-PRESCRIBE-' and current:
        target = values['-TARGET-'].strip()
        db.prescribe(current, exercise_of[values['-EX-']], arm_of[values['-ARM-']],
                     float(target) if target else None, int(values['-SETS-']),
                     int(values['-REPS-']), int(values['-CAL-']))
        refresh(current)
      elif event == '-RECAL-':
        prescription = selected_prescription('-PRESCRIPTIONS-', current)
        if prescription:
          db.clear_reference(prescription['id'])
          refresh(current)
      elif event == '-CHART-BTN-':
        prescription = selected_prescription('-PRESCRIPTIONS-', current)
        if prescription:
          history = [h for h in db.history(current, prescription['exercise'])
                     if h['arm'] == prescription['arm']]
          if history:
            progress_chart(history, chart_path, prescription_label(prescription),
                           prescription['target_angle'])
            window['-CHART-'].update(filename=str(chart_path))
      elif event == '-START-':
        prescription = selected_prescription('-P-PRESCRIPTIONS-', current)
        if not prescription:
          sg.popup_ok('Önce hastayı ve reçeteyi seçin.')
          continue
        lines = []
        for set_number in range(1, prescription['sets'] + 1):
          if sg.popup_ok_cancel(f'Set {set_number}/{prescription["sets"]}: hazır olunca Tamam.') \
              != 'OK':
            break
          summary = run_set(db, prescription, args.model, values['-SOURCE-'].strip(), set_number)
          lines.append(f'Set {set_number}: {summary_text(summary)}')
          window['-RESULT-'].update('\n'.join(lines[-3:]))
          prescription = db.prescription(prescription['id'])   # reference may now be stored
        refresh(current)
    except (ValueError, KeyError) as error:
      sg.popup_ok(f'Hata: {error}')
  window.close()
  db.close()
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
