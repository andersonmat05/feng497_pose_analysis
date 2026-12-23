"""Count exercise repetitions separated by a recognized rest pose."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class MovementTiming:
    reach_ms: Optional[int]
    return_ms: Optional[int] = None


class PoseSession:
    def __init__(self, templates):
        self.templates = {item['pose_id']: item for item in templates}
        self.scores = {key: [] for key, item in self.templates.items()
                       if item['name'].strip()}
        self.timings = {key: [] for key in self.scores}
        self.last_rest_ms = None
        self.last_pose_ms = None
        self.pending_timing = None
        self.armed = False
        self.active_id = None
        self.active_scores = []

    def _finish_active(self):
        if self.active_id is not None and self.active_scores:
            self.scores[self.active_id].append(
                sum(self.active_scores) / len(self.active_scores))
        self.active_id = None
        self.active_scores = []

    def observe(self, assessment, timestamp_ms=None):
        """Time transitions between recognized frames, excluding pose holds."""
        if assessment is None or assessment.pose_id not in self.templates:
            return
        pose_id = assessment.pose_id
        if not self.templates[pose_id]['name'].strip():
            self._finish_active()
            if (self.pending_timing is not None and self.last_pose_ms is not None
                    and timestamp_ms is not None):
                self.pending_timing.return_ms = timestamp_ms - self.last_pose_ms
            self.pending_timing = None
            self.last_rest_ms = timestamp_ms
            self.armed = True
        elif pose_id == self.active_id:
            self.active_scores.append(assessment.score)
            self.last_pose_ms = timestamp_ms
        else:
            self._finish_active()
            if self.armed:
                self.armed = False
                self.active_id = pose_id
                self.active_scores = [assessment.score]
                self.last_pose_ms = timestamp_ms
                reach_ms = (timestamp_ms - self.last_rest_ms
                            if timestamp_ms is not None and self.last_rest_ms is not None
                            else None)
                # A different exercise can end scoring before we see rest again.
                self.pending_timing = MovementTiming(reach_ms)
                self.timings[pose_id].append(self.pending_timing)

    def results(self):
        self._finish_active()
        rows = []
        all_scores = []
        for pose_id, scores in self.scores.items():
            all_scores.extend(scores)
            rows.append((self.templates[pose_id]['name'], pose_id, len(scores),
                         sum(scores) / len(scores) if scores else None))
        general = sum(all_scores) / len(all_scores) if all_scores else None
        return rows, general


def _average_seconds(durations_ms):
    known = [ms for ms in durations_ms if ms is not None]
    return f'{sum(known) / len(known) / 1000:.3f}' if known else '-'


def show_session_summary(session, sg):
    """Display counts and per-repetition averages in a PySimpleGUI window."""
    rows, general = session.results()
    values = []
    for name, pose_id, count, average in rows:
        timings = session.timings[pose_id]
        values.append([name, count, f'{average:.1f}' if average is not None else '-',
                       _average_seconds(t.reach_ms for t in timings),
                       _average_seconds(t.return_ms for t in timings)])
    general_text = f'{general:.1f}/100' if general is not None else '-'
    headings = ['Exercise', 'Repetitions', 'Score', 'Avg. reach (s)', 'Avg. return (s)']
    layout = [[sg.Table(values=values, headings=headings,
                        auto_size_columns=True, num_rows=max(1, min(12, len(values))),
                        justification='left', hide_vertical_scroll=False)],
              [sg.Text(f'General score  {general_text}')],
              [sg.Button('Close')]]
    window = sg.Window('Results', layout, finalize=True)
    window.read()
    window.close()
