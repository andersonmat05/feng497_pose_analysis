"""Count exercise repetitions separated by a recognized rest pose."""


class PoseSession:
    def __init__(self, templates):
        self.templates = {item['pose_id']: item for item in templates}
        self.scores = {key: [] for key, item in self.templates.items()
                       if item['name'].strip()}
        self.armed = False
        self.active_id = None
        self.active_scores = []

    def _finish_active(self):
        if self.active_id is not None and self.active_scores:
            self.scores[self.active_id].append(
                sum(self.active_scores) / len(self.active_scores))
        self.active_id = None
        self.active_scores = []

    def observe(self, assessment):
        """Record one recognized frame. Unknown frames do not establish rest."""
        if assessment is None or assessment.pose_id not in self.templates:
            return
        pose_id = assessment.pose_id
        if not self.templates[pose_id]['name'].strip():
            self._finish_active()
            self.armed = True
        elif pose_id == self.active_id:
            self.active_scores.append(assessment.score)
        else:
            self._finish_active()
            if self.armed:
                self.armed = False
                self.active_id = pose_id
                self.active_scores = [assessment.score]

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


def show_session_summary(session, sg):
    """Display counts and per-repetition averages in a PySimpleGUI window."""
    rows, general = session.results()
    values = [[name, count, f'{average:.1f}' if average is not None else '-']
              for name, _, count, average in rows]
    general_text = f'{general:.1f}/100' if general is not None else '-'
    layout = [[sg.Table(values=values, headings=['Exercise', 'Repetitions', 'Score'],
                        auto_size_columns=True, num_rows=max(1, min(12, len(values))),
                        justification='left', hide_vertical_scroll=False)],
              [sg.Text(f'General score  {general_text}')],
              [sg.Button('Close')]]
    window = sg.Window('Results', layout, finalize=True)
    window.read()
    window.close()
