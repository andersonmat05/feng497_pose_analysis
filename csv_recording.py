import csv
from pathlib import Path


RECORDED_LANDMARKS = tuple(range(11, 25))
RECORDED_JOINTS = ('l_sh', 'l_el', 'r_sh', 'r_el')


def get_csv_path(video_source, cap_source):
  """Return the output CSV path for a video file or camera source."""
  if isinstance(cap_source, int):
    return 'pose_data.csv'
  video_path = Path(video_source)
  return video_path.with_name(f'{video_path.stem}_data.csv')


class PoseCsvRecorder:
  """Write world landmarks and joint rotations to a CSV file."""

  def __init__(self, path):
    self.file = open(path, mode='w', newline='')
    self.writer = csv.writer(self.file)
    header = ['frame', 'timestamp']
    for index in RECORDED_LANDMARKS:
      header.extend([f'x{index}', f'y{index}', f'z{index}', f'v{index}'])
    for joint in RECORDED_JOINTS:
      header.extend([f'{joint}_yaw', f'{joint}_pitch', f'{joint}_roll'])
    header.extend(['spine_yaw', 'spine_pitch', 'spine_roll'])
    self.writer.writerow(header)

  def write(self, frame_count, timestamp_ms, landmarks, rotations, spine_rotations):
    row = [frame_count, timestamp_ms]
    for index in RECORDED_LANDMARKS:
      landmark = landmarks[index]
      row.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
    for joint in RECORDED_JOINTS:
      yaw, pitch, roll, _ = rotations[joint]
      row.extend([yaw, pitch, roll])
    row.extend(spine_rotations[:3])
    self.writer.writerow(row)

  def close(self):
    self.file.close()