import ast
import csv
from copy import deepcopy
from functools import lru_cache
import io
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pose_io import (PoseCsvRecorder, create_pose_template_csv, get_csv_path,
                     get_pose_template_csv_path, load_pose_templates,
                     RECORDED_JOINTS)
from pose_session import PoseSession


@lru_cache(maxsize=None)
def _source_tree(source):
    return ast.parse(Path(source).read_text(encoding='utf-8'))


def load_function(name, namespace, source='pose_processing.py'):
    if name == 'run' and source == 'pose_analysis.py':
        namespace.setdefault('PoseSession', PoseSession)
        namespace.setdefault('show_session_summary', Mock())
        namespace.setdefault('sg', Mock())
        namespace.setdefault('_load_ui', lambda: (namespace['sg'], namespace.get('VideoPreview')))
        namespace.setdefault('always_write', False)
        namespace.setdefault(
            '_keep_first_pose',
            load_function('_keep_first_pose', {}, source='pose_analysis.py'))
        namespace.setdefault(
            '_reuse_missing_arm_landmarks',
            load_function('_reuse_missing_arm_landmarks',
                          {'copy': __import__('copy'), 'math': math},
                          source='pose_analysis.py'))
    tree = _source_tree(source)
    function = deepcopy(next(node for node in tree.body
                             if isinstance(node, ast.FunctionDef) and node.name == name))
    function.returns = None
    for arg in function.args.args:
        arg.annotation = None
    exec(compile(ast.Module(body=[function], type_ignores=[]), source, 'exec'), namespace)
    return namespace[name]


def load_class(name, namespace, source='pose_analysis.py'):
    tree = _source_tree(source)
    node = deepcopy(next(node for node in tree.body
                         if isinstance(node, ast.ClassDef) and node.name == name))
    exec(compile(ast.Module(body=[node], type_ignores=[]), source, 'exec'), namespace)
    return namespace[name]


MATCH_POSE_TEMPLATE = load_function(
    'match_pose_template', {'math': math, 'RECORDED_JOINTS': RECORDED_JOINTS},
    source='pose_analysis.py')


def landmarks(x, visibility):
    return [SimpleNamespace(x=x, y=x, z=x, visibility=visibility) for _ in range(33)]


class OutputBuffer(io.StringIO):
    def close(self):
        pass


class CsvRecorderTests(unittest.TestCase):
    def test_locked_output_shows_retry_warning_and_releases_resources(self):
        capture = Mock()
        capture.isOpened.return_value = True
        cv2 = Mock(VideoCapture=Mock(return_value=capture))
        detector = Mock()
        vision = SimpleNamespace(
            PoseLandmarkerOptions=Mock(), RunningMode=SimpleNamespace(VIDEO=1),
            PoseLandmarker=SimpleNamespace(create_from_options=Mock(return_value=detector)))
        python = SimpleNamespace(BaseOptions=Mock(Delegate=SimpleNamespace(CPU=1, GPU=2)))
        popup_ok = Mock()
        output_path = Path('extension_data.csv')
        namespace = dict(
            cv2=cv2, vision=vision, python=python,
            PoseCsvRecorder=Mock(side_effect=PermissionError('file is locked')),
            get_csv_path=Mock(return_value=output_path),
            sg=SimpleNamespace(popup_ok=popup_ok))
        run = load_function('run', namespace, source='pose_analysis.py')

        run('model', 'video')

        popup_message = popup_ok.call_args.args[0]
        self.assertIn(str(output_path), popup_message)
        self.assertIn('close', popup_message.lower())
        self.assertIn('retry', popup_message.lower())
        capture.release.assert_called_once_with()
        detector.close.assert_called_once_with()

    def test_pose_template_has_matching_rotation_columns_and_preserves_existing_file(self):
        expected_rotations = [f'{joint}_{axis}'
                              for joint in ('l_sh', 'l_el', 'r_sh', 'r_el', 'spine')
                              for axis in ('yaw', 'pitch', 'roll')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.csv'
            self.assertTrue(create_pose_template_csv(path))
            with path.open(newline='') as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows, [['pose_id', 'name', *expected_rotations]])

            path.write_text('existing labels\n', encoding='utf-8')
            self.assertFalse(create_pose_template_csv(path))
            self.assertEqual(path.read_text(encoding='utf-8'), 'existing labels\n')

    def test_pose_template_path_is_default(self):
        self.assertEqual(get_pose_template_csv_path(), 'pose_templates.csv')

    def test_pose_template_match_uses_best_wrapped_angle_score(self):
        columns = [f'{joint}_{axis}'
                   for joint in ('l_sh', 'l_el', 'r_sh', 'r_el', 'spine')
                   for axis in ('yaw', 'pitch', 'roll')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.csv'
            with path.open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(['pose_id', 'name', *columns])
                writer.writerow(['wrapped', 'Near boundary', '-179', *([''] * 14)])
                writer.writerow(['distant', 'Far away', '90', *([''] * 14)])

            templates = load_pose_templates(path)
            rotations = {joint: (None, None, None, None)
                         for joint in ('l_sh', 'l_el', 'r_sh', 'r_el')}
            rotations['l_sh'] = (179, None, None, None)
            match = MATCH_POSE_TEMPLATE(rotations, (None, None, None, None), templates)

        self.assertEqual(match[0], 'wrapped')
        self.assertAlmostEqual(match[1], 1 - 2 / 180)

    def test_pose_template_match_returns_none_without_comparable_angles(self):
        columns = [f'{joint}_{axis}'
                   for joint in ('l_sh', 'l_el', 'r_sh', 'r_el', 'spine')
                   for axis in ('yaw', 'pitch', 'roll')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.csv'
            with path.open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(['pose_id', 'name', *columns])
                writer.writerow(['empty', 'No angles', *([''] * len(columns))])
            templates = load_pose_templates(path)

        rotations = {joint: (None, None, None, None)
                     for joint in ('l_sh', 'l_el', 'r_sh', 'r_el')}
        self.assertIsNone(MATCH_POSE_TEMPLATE(rotations, (None, None, None, None), templates))


class VideoSourceTests(unittest.TestCase):
    def test_unopenable_video_shows_popup_and_releases_resources(self):
        capture = Mock()
        capture.isOpened.return_value = False
        detector = Mock()
        cv2 = Mock(VideoCapture=Mock(return_value=capture))
        vision = SimpleNamespace(
            PoseLandmarkerOptions=Mock(), RunningMode=SimpleNamespace(VIDEO=1),
            PoseLandmarker=SimpleNamespace(create_from_options=Mock(return_value=detector)))
        python = SimpleNamespace(BaseOptions=Mock(Delegate=SimpleNamespace(CPU=1, GPU=2)))
        popup_ok = Mock()
        run = load_function(
            'run',
            dict(cv2=cv2, vision=vision, python=python,
                 sg=SimpleNamespace(popup_ok=popup_ok)),
            source='pose_analysis.py')

        run('model', 'missing-video.mp4')

        popup_message = popup_ok.call_args.args[0]
        self.assertIn('missing-video.mp4', popup_message)
        self.assertIn('open', popup_message.lower())
        capture.release.assert_called_once_with()
        detector.close.assert_called_once_with()

    def test_run_without_source_shows_popup_without_opening_capture(self):
        popup_ok = Mock()
        cv2 = Mock()
        python = SimpleNamespace(BaseOptions=Mock(Delegate=SimpleNamespace(CPU=1, GPU=2)))
        run = load_function(
            'run',
            dict(cv2=cv2, python=python, sg=SimpleNamespace(popup_ok=popup_ok)),
            source='pose_analysis.py')

        run('model', '')

        popup_ok.assert_called_once()
        self.assertIn('source', popup_ok.call_args.args[0].lower())
        cv2.VideoCapture.assert_not_called()

    def test_main_exits_without_popup_when_selection_is_cancelled(self):
        parser = Mock()
        parser.parse_args.return_value = SimpleNamespace(model='model', video=None, delegate='cpu',
                                                        headless=False, preview=False)
        popup_ok = Mock()
        run = Mock()
        main = load_function(
            'main',
            dict(argparse=SimpleNamespace(ArgumentParser=Mock(return_value=parser),
                                          RawDescriptionHelpFormatter=object),
                 __doc__='Pose analysis', MODEL_REPO='repo', MODEL_FILENAME='model.task',
                 hf_hub_download=Mock(), select_file=Mock(return_value=(None, 'cpu')),
                 DELEGATES={'cpu': 1}, run=run, sg=SimpleNamespace(popup_ok=popup_ok)),
            source='pose_analysis.py')

        main([])

        popup_ok.assert_not_called()
        run.assert_not_called()


class PreviewSizingTests(unittest.TestCase):
    def test_initial_size_fits_landscape_portrait_and_odd_dimensions(self):
        calculate = load_function('calculate_preview_size', {}, source='pose_view.py')
        self.assertEqual(calculate(1920, 1080, 1200, 800), (1200, 675))
        self.assertEqual(calculate(1080, 1920, 1200, 800), (450, 800))
        self.assertEqual(calculate(641, 479, 320, 240), (320, 239))
        self.assertEqual(calculate(320, 240, 1200, 800), (320, 240))

    def test_fit_frame_preserves_aspect_ratio_and_centers_black_margins(self):
        import numpy as np

        cv2 = SimpleNamespace(INTER_AREA=1, INTER_LINEAR=2,
                              resize=lambda frame, size, interpolation: np.full(
                                  (size[1], size[0], 3), 7, dtype=frame.dtype))
        fit = load_function('fit_preview_frame', {'cv2': cv2, 'np': np}, source='pose_view.py')
        source = np.full((3, 5, 3), 9, dtype=np.uint8)
        canvas = fit(source, 8, 8)
        self.assertEqual(canvas.shape, (8, 8, 3))
        self.assertTrue(np.all(canvas[:1] == 0))
        self.assertTrue(np.all(canvas[6:] == 0))
        self.assertTrue(np.all(canvas[1:6] == 7))
        resized_dimensions = (8, 5)
        self.assertAlmostEqual(resized_dimensions[0] / resized_dimensions[1], 5 / 3, delta=0.1)

    def test_preview_resize_handles_minimized_canvas(self):
        import numpy as np

        cv2 = SimpleNamespace(INTER_AREA=1, INTER_LINEAR=2,
                              resize=lambda frame, size, interpolation: np.ones(
                                  (size[1], size[0], 3), dtype=frame.dtype))
        fit = load_function('fit_preview_frame', {'cv2': cv2, 'np': np}, source='pose_view.py')
        canvas = fit(np.ones((4, 6, 3), dtype=np.uint8), 0, 0)
        self.assertEqual(canvas.shape, (1, 1, 3))


class FakePreviewCanvas:
    def __init__(self, _root, **_kwargs):
        self.width = 640
        self.height = 480

    def pack(self, **_kwargs):
        pass


class FakePreviewRoot:
    def __init__(self):
        self.bindings = {}
        self.attributes_calls = []
        self.geometries = []
        self.destroyed = False
        self.close_callback = None

    def title(self, _title):
        pass

    def geometry(self, geometry):
        self.geometries.append(geometry)

    def protocol(self, _name, callback):
        self.close_callback = callback

    def bind_all(self, key, callback):
        self.bindings[key] = callback

    def attributes(self, *args):
        self.attributes_calls.append(args)

    def destroy(self):
        self.destroyed = True


class PreviewWindowTests(unittest.TestCase):
    def setUp(self):
        self.root = FakePreviewRoot()
        fake_tk = SimpleNamespace(Tk=lambda: self.root, Canvas=FakePreviewCanvas,
                                  BOTH='both', TclError=RuntimeError)
        namespace = {
            'tk': fake_tk,
            'get_screen_work_area': lambda _root: (1000, 800),
            'calculate_preview_size': load_function(
                'calculate_preview_size', {}, source='pose_view.py'),
        }
        self.preview = load_class('VideoPreview', namespace, source='pose_view.py')(1600, 900)

    def test_fullscreen_shortcuts_and_escape_restore_window(self):
        self.root.bindings['<F11>']()
        self.assertEqual(self.root.attributes_calls[-1], ('-fullscreen', True))
        self.root.bindings['<Escape>']()
        self.assertEqual(self.root.attributes_calls[-1], ('-fullscreen', False))
        self.assertEqual(self.root.geometries[-1], '900x506')
        self.root.bindings['<KeyPress-f>']()
        self.assertEqual(self.root.attributes_calls[-1], ('-fullscreen', True))

    def test_q_and_window_close_destroy_preview_once(self):
        self.root.bindings['<KeyPress-q>']()
        self.root.close_callback()
        self.assertTrue(self.root.destroyed)
        self.assertTrue(self.preview.closed)


class PreviewFactory:
    def __init__(self):
        self.frames = []
        self.closed = False

    def show(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        self.closed = True


class Vector(tuple):
    def __neg__(self):
        return Vector(-value for value in self)


class ForearmTwistTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        namespace = {'np': np, 'math': math}
        for name in ('_unit_vector', '_rotation_between', '_make_frame',
                     '_rotation_to_euler_zxy', 'calculate_torso_basis', 'calculate_rotations'):
            load_function(name, namespace)
        self.rotations = load_function('get_pose_rotations', namespace)
        self.world = landmarks(0, 1)
        for i, p in {11: (1, 1, 0), 12: (-1, 1, 0),
                     23: (1, 0, 0), 24: (-1, 0, 0),
                     13: (2, 1, 0), 15: (3, 1, 0),
                     14: (-2, 1, 0), 16: (-3, 1, 0),
                     17: (3, 1, -1), 21: (3, 1, 1),
                     18: (-3, 1, -1), 22: (-3, 1, 1)}.items():
            self.world[i].x, self.world[i].y, self.world[i].z = p

    def test_both_forearms_follow_pinky_thumb_direction_not_index(self):
        before = self.rotations(self.world)
        self.world[19].x = self.world[20].x = 100
        unchanged = self.rotations(self.world)
        for side in ('l_el', 'r_el'):
            self.np.testing.assert_allclose(before[side][3], unchanged[side][3])
        for pinky, thumb in ((17, 21), (18, 22)):
            self.world[pinky].y, self.world[pinky].z = -1, 0
            self.world[thumb].y, self.world[thumb].z = 1, 0
        after = self.rotations(self.world)
        for side in ('l_el', 'r_el'):
            self.assertFalse(self.np.allclose(before[side][3], after[side][3]))
            self.assertFalse(self.np.allclose(before[side][:3], after[side][:3]))

    def test_invalid_hand_direction_falls_back_to_parent_basis(self):
        for direction in ((0, 0, 0), (1, 0, 0), (math.nan, 0, 0)):
            for pinky, thumb in ((17, 21), (18, 22)):
                self.world[thumb].x = self.world[pinky].x + direction[0]
                self.world[thumb].y = self.world[pinky].y + direction[1]
                self.world[thumb].z = self.world[pinky].z + direction[2]
            result = self.rotations(self.world)
            for side in ('l_el', 'r_el'):
                self.assertTrue(self.np.isfinite(result[side][:3]).all())
                self.assertTrue(self.np.isfinite(result[side][3]).all())


class JointRotationTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        namespace = {'np': np, 'math': math}
        for name in ('_unit_vector', '_rotation_between', '_make_frame',
                     '_rotation_to_euler_zxy', 'calculate_torso_basis', 'calculate_rotations'):
            load_function(name, namespace)
        self.rotations = load_function('get_pose_rotations', namespace)
        self.world = landmarks(0, 1)
        coordinates = {
            11: (1, 1, 0), 12: (-1, 1, 0), 23: (1, 0, 0), 24: (-1, 0, 0),
            13: (2, 1, 0), 15: (3, 1, 0), 17: (3, 0.5, 0), 21: (3, 1.5, 0),
            14: (-2, 1, 0), 16: (-3, 1, 0), 18: (-3, 0.5, 0), 22: (-3, 1.5, 0),
        }
        for index, point in coordinates.items():
            self.world[index].x, self.world[index].y, self.world[index].z = point

    def test_t_pose_has_zero_rotation_for_both_sides(self):
        result = self.rotations(self.world)
        for joint in ('l_sh', 'l_el', 'r_sh', 'r_el'):
            self.np.testing.assert_allclose(result[joint][:3], (0, 0, 0), atol=1e-6)
            self.assertTrue(self.np.isfinite(result[joint][3]).all())

    def test_parent_motion_is_removed_from_elbow_rotation(self):
        angle = math.radians(35)
        rotation = self.np.array([[math.cos(angle), -math.sin(angle), 0],
                                  [math.sin(angle), math.cos(angle), 0],
                                  [0, 0, 1]])
        for shoulder, indices in ((11, (13, 15, 17, 21)), (12, (14, 16, 18, 22))):
            center = self.np.array([getattr(self.world[shoulder], axis) for axis in ('x', 'y', 'z')])
            for index in indices:
                point = self.np.array([getattr(self.world[index], axis) for axis in ('x', 'y', 'z')])
                point = center + rotation @ (point - center)
                self.world[index].x, self.world[index].y, self.world[index].z = point

        result = self.rotations(self.world)
        for side in ('l', 'r'):
            self.np.testing.assert_allclose(result[f'{side}_sh'][0], 35, atol=1e-5)
            self.np.testing.assert_allclose(result[f'{side}_el'][:3], (0, 0, 0), atol=1e-5)

    def test_elbow_flexion_and_forearm_twist_are_measured_relative_to_parent(self):
        angle = math.radians(30)
        rotation = self.np.array([[math.cos(angle), -math.sin(angle), 0],
                                  [math.sin(angle), math.cos(angle), 0],
                                  [0, 0, 1]])
        elbow = self.np.array([self.world[13].x, self.world[13].y, self.world[13].z])
        for index in (15, 17, 21):
            point = self.np.array([getattr(self.world[index], axis) for axis in ('x', 'y', 'z')])
            point = elbow + rotation @ (point - elbow)
            self.world[index].x, self.world[index].y, self.world[index].z = point
        flexed = self.rotations(self.world)
        self.np.testing.assert_allclose(flexed['l_el'][1], 30, atol=1e-5)
        self.np.testing.assert_allclose(flexed['l_sh'][:3], (0, 0, 0), atol=1e-5)

        before_twist = flexed['l_el']
        wrist = self.world[15]
        for index in (17, 21):
            point = self.np.array([getattr(self.world[index], axis) for axis in ('x', 'y', 'z')])
            center = self.np.array([wrist.x, wrist.y, wrist.z])
            point = center + self.np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) @ (point - center)
            self.world[index].x, self.world[index].y, self.world[index].z = point
        twisted = self.rotations(self.world)['l_el']
        self.assertFalse(self.np.allclose(before_twist[3], twisted[3]))
        self.assertFalse(self.np.allclose(before_twist[:3], twisted[:3]))

    def test_rotations_are_invariant_to_rigid_world_transform(self):
        before = self.rotations(self.world)
        a, b = math.radians(31), math.radians(-18)
        rz = self.np.array([[math.cos(a), -math.sin(a), 0],
                            [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        rx = self.np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)],
                            [0, math.sin(b), math.cos(b)]])
        transform = rz @ rx
        for point in self.world:
            coordinates = transform @ self.np.array([point.x, point.y, point.z]) + (4, -2, 7)
            point.x, point.y, point.z = coordinates
        after = self.rotations(self.world)
        for joint in ('l_sh', 'l_el', 'r_sh', 'r_el'):
            self.np.testing.assert_allclose(after[joint][:3], before[joint][:3], atol=1e-5)
            after_basis = self.np.column_stack(after[joint][3])
            before_basis = self.np.column_stack(before[joint][3])
            self.np.testing.assert_allclose(after_basis, transform @ before_basis, atol=1e-5)

    def test_invalid_torso_or_bone_returns_unavailable_rotations(self):
        self.world[11].x, self.world[11].y, self.world[11].z = -1, 1, 0
        result = self.rotations(self.world)
        self.assertTrue(all(result[joint] == (None, None, None, None)
                            for joint in ('l_sh', 'l_el', 'r_sh', 'r_el')))

        self.setUp()
        self.world[13].x, self.world[13].y, self.world[13].z = (1, 1, 0)
        result = self.rotations(self.world)
        self.assertEqual(result['l_sh'], (None, None, None, None))
        self.assertEqual(result['l_el'], (None, None, None, None))
        self.assertTrue(self.np.isfinite(result['r_sh'][:3]).all())


class RotationMatrixTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.euler = load_function('_rotation_to_euler_zxy', {'np': np})

    @staticmethod
    def matrix_from_zxy(yaw, pitch, roll):
        import numpy as np
        yaw, pitch, roll = np.radians((yaw, pitch, roll))
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                       [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)],
                       [0, np.sin(pitch), np.cos(pitch)]])
        ry = np.array([[np.cos(roll), 0, np.sin(roll)], [0, 1, 0],
                       [-np.sin(roll), 0, np.cos(roll)]])
        return rz @ rx @ ry

    def test_zxy_decomposition_reconstructs_rotation(self):
        matrix = self.matrix_from_zxy(23, -31, 47)
        angles = self.euler(matrix)
        self.np.testing.assert_allclose(angles, (23, -31, 47), atol=1e-5)
        self.np.testing.assert_allclose(self.matrix_from_zxy(*angles), matrix, atol=1e-6)

    def test_gimbal_lock_selects_zero_roll_and_reconstructs(self):
        for pitch, yaw, roll in ((90, 35, -15), (-90, 50, 20)):
            matrix = self.matrix_from_zxy(yaw, pitch, roll)
            angles = self.euler(matrix)
            self.assertEqual(angles[2], 0)
            self.np.testing.assert_allclose(self.matrix_from_zxy(*angles), matrix, atol=1e-6)

    def test_parallel_antiparallel_and_degenerate_bones_are_safe(self):
        namespace = {'np': self.np, 'math': math}
        for name in ('_unit_vector', '_rotation_between', '_make_frame', '_rotation_to_euler_zxy',
                     'calculate_rotations'):
            load_function(name, namespace)
        align = namespace['_rotation_between']
        source = self.np.array((0.0, 1.0, 0.0))
        for target in (source, -source):
            rotation = align(source, target)
            self.np.testing.assert_allclose(rotation @ source, target, atol=1e-6)
            self.np.testing.assert_allclose(rotation.T @ rotation, self.np.eye(3), atol=1e-6)
        point = SimpleNamespace(x=0, y=0, z=0)
        endpoint = SimpleNamespace(x=0, y=0, z=0)
        identity = (self.np.eye(3)[:, 0], self.np.eye(3)[:, 1], self.np.eye(3)[:, 2])
        self.assertEqual(namespace['calculate_rotations'](point, endpoint, identity),
                         (None, None, None, None))


class BoneRenderingTests(unittest.TestCase):
    def setUp(self):
        self.cv2 = Mock(LINE_AA=1)
        numpy = SimpleNamespace(array=lambda points, dtype: points, int32=int)
        self.draw = load_function('draw_bone', dict(math=math, cv2=self.cv2, np=numpy))

    def test_twist_changes_box_edges_while_centers_stay_on_endpoints(self):
        x = Vector((1, 0, 0))
        y = Vector((0, 1, 0))
        z = Vector((0, 0, 1))
        self.draw(None, (50, 0), (50, 100), (x, y, z))
        first = [call.args[1:3] for call in self.cv2.line.call_args_list]
        self.cv2.reset_mock()
        diagonal = math.sqrt(0.5)
        self.draw(None, (50, 0), (50, 100),
                  (Vector((diagonal, 0, diagonal)), y, Vector((-diagonal, 0, diagonal))))
        second = [call.args[1:3] for call in self.cv2.line.call_args_list]
        self.assertEqual(len(first), 12)
        self.assertEqual(len(second), 12)
        self.assertNotEqual(first, second)
        for edges in (first, second):
            for i in range(0, 12, 3):
                start, end = edges[i + 2]
                self.assertEqual((end[0] - start[0], end[1] - start[1]), (0, 100))
        self.cv2.fillConvexPoly.assert_not_called()

    def test_degenerate_or_nonfinite_bones_are_not_drawn(self):
        x, y, z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
        self.draw(None, (5, 5), (5, 5), (x, y, z))
        self.draw(None, (5, 5), (5, 50), (Vector((math.nan, 0, 0)), y, z))
        self.cv2.line.assert_not_called()

    def test_edges_use_local_axis_colors(self):
        x, y, z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
        self.draw(None, (50, 0), (50, 100), (x, y, z))
        colors = [call.args[3] for call in self.cv2.line.call_args_list]
        self.assertEqual(colors, [(0, 0, 255), (0, 0, 255), (0, 255, 0),
                                  (255, 0, 0), (255, 0, 0), (0, 255, 0)] * 2)


class SpineTwistTests(unittest.TestCase):
    def setUp(self):
        self.twist = load_function('calculate_spine_twist', dict(math=math))
        self.world = landmarks(0, 1)
        for i, p in {11: (1, 1, 0), 12: (-1, 1, 0),
                     23: (1, 0, 0), 24: (-1, 0, 0)}.items():
            self.world[i] = SimpleNamespace(x=p[0], y=p[1], z=p[2], visibility=1)

    def test_signed_twist_and_rigid_rotation_invariance(self):
        self.assertAlmostEqual(self.twist(self.world), 0)
        self.world[11].x, self.world[11].z = 0, -1
        self.world[12].x, self.world[12].z = 0, 1
        self.assertAlmostEqual(self.twist(self.world), 90)
        rotated = [SimpleNamespace(x=-p.z + 3, y=p.y + 2, z=p.x - 4) for p in self.world]
        self.assertAlmostEqual(self.twist(rotated), 90)
        self.world[11].z, self.world[12].z = 1, -1
        self.assertAlmostEqual(self.twist(self.world), -90)

    def test_degenerate_and_nonfinite_geometry(self):
        self.world[11] = self.world[12]
        self.assertIsNone(self.twist(self.world))
        self.world[11] = SimpleNamespace(x=math.nan, y=0, z=0)
        self.assertIsNone(self.twist(self.world))

    def test_torso_basis_tracks_shoulders_and_rejects_bad_geometry(self):
        basis = load_function('calculate_torso_basis', dict(math=math))
        self.assertEqual(basis(self.world), ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        self.world[11].x, self.world[11].z = 0, -1
        self.world[12].x, self.world[12].z = 0, 1
        self.assertEqual(basis(self.world)[0], (0, 0, -1))
        self.world[11] = self.world[12]
        self.assertIsNone(basis(self.world))
        self.world[11] = SimpleNamespace(x=math.nan, y=0, z=0)
        self.assertIsNone(basis(self.world))


class SpineRotationTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        namespace = {'math': math, 'np': np}
        for name in ('_unit_vector', '_rotation_to_euler_zxy', 'calculate_torso_basis',
                     'calculate_spine_rotations'):
            load_function(name, namespace)
        self.calculate = namespace['calculate_spine_rotations']
        self.np = np
        self.world = landmarks(0, 1)
        for index, point in {
            11: (1, 1, 0), 12: (-1, 1, 0),
            23: (1, 0, 0), 24: (-1, 0, 0),
        }.items():
            self.set_point(index, point)

    def set_point(self, index, point):
        self.world[index].x, self.world[index].y, self.world[index].z = point

    def test_spine_angles_measure_yaw_pitch_and_roll_against_pelvis(self):
        self.assertAlmostEqual(self.calculate(self.world)[0], 0)
        self.assertAlmostEqual(self.calculate(self.world)[1], 0)
        self.assertAlmostEqual(self.calculate(self.world)[2], 0)

        angle = math.radians(30)
        cosine, sine = math.cos(angle), math.sin(angle)
        self.set_point(11, (cosine, cosine, sine))
        self.set_point(12, (-cosine, cosine, sine))
        self.np.testing.assert_allclose(self.calculate(self.world)[:3], (0, 30, 0), atol=1e-5)

        self.set_point(11, (-sine + cosine, cosine + sine, 0))
        self.set_point(12, (-sine - cosine, cosine - sine, 0))
        self.np.testing.assert_allclose(self.calculate(self.world)[:3], (30, 0, 0), atol=1e-5)

        self.set_point(11, (cosine, 1, -sine))
        self.set_point(12, (-cosine, 1, sine))
        self.np.testing.assert_allclose(self.calculate(self.world)[:3], (0, 0, 30), atol=1e-5)

    def test_invalid_spine_geometry_returns_unavailable_angles_and_basis(self):
        self.set_point(11, (0, 1, 0))
        self.set_point(12, (0, 1, 0))
        self.assertEqual(self.calculate(self.world), (None, None, None, None))


class SinglePersonDetectionTests(unittest.TestCase):
    def test_keep_first_pose_trims_every_person_specific_output(self):
        first_landmarks = landmarks(1.0, 1.0)
        first_world_landmarks = landmarks(2.0, 1.0)
        first_mask = object()
        result = SimpleNamespace(
            pose_landmarks=[first_landmarks, landmarks(3.0, 1.0)],
            pose_world_landmarks=[first_world_landmarks, landmarks(4.0, 1.0)],
            segmentation_masks=[first_mask, object()])
        keep_first_pose = load_function('_keep_first_pose', {}, source='pose_analysis.py')

        self.assertIs(keep_first_pose(result), result)
        self.assertEqual(len(result.pose_landmarks), 1)
        self.assertEqual(len(result.pose_world_landmarks), 1)
        self.assertEqual(len(result.segmentation_masks), 1)
        self.assertIs(result.pose_landmarks[0], first_landmarks)
        self.assertIs(result.pose_world_landmarks[0], first_world_landmarks)
        self.assertIs(result.segmentation_masks[0], first_mask)


class TimestampTests(unittest.TestCase):
    def test_video_and_camera_timestamps_increase_and_match_recording(self):
        video_with_extension = Path('folder with spaces') / 'practice.session.v2.mp4'
        video_without_extension = Path('folder with spaces') / 'practice session'
        for source, positions, clock, expected, csv_path in (
            (str(video_with_extension), [0, 40, 40, 20, 100], [], [0, 40, 41, 42, 100],
             video_with_extension.with_name('practice.session.v2_data.csv')),
            (str(video_without_extension), [0, 40, 40, 20, 100], [], [0, 40, 41, 42, 100],
             video_without_extension.with_name('practice session_data.csv')),
            ('1', [], [100, 100, 99, 102, 102], [100, 101, 102, 103, 104], 'webcam.csv'),
        ):
            with self.subTest(source=source):
                capture = Mock()
                capture.isOpened.side_effect = [True] * 6 + [False]
                capture.read.return_value = (True, object())
                capture.get.side_effect = positions
                cv2 = Mock(CAP_PROP_POS_MSEC=0, COLOR_BGR2RGB=1, COLOR_RGB2BGR=2, WND_PROP_VISIBLE=3)
                cv2.VideoCapture.return_value = capture
                cv2.waitKey.return_value = 0
                cv2.getWindowProperty.return_value = 1
                detector = Mock()
                detector.detect_for_video.return_value = SimpleNamespace(pose_world_landmarks=[landmarks(1, 1)])
                vision = SimpleNamespace(PoseLandmarkerOptions=Mock(), RunningMode=SimpleNamespace(VIDEO=1),
                                         PoseLandmarker=SimpleNamespace(create_from_options=Mock(return_value=detector)))
                python = SimpleNamespace(BaseOptions=Mock(Delegate=SimpleNamespace(CPU=1, GPU=2)))
                output = OutputBuffer()
                preview = PreviewFactory()
                template_path = 'pose_templates.csv'
                create_template = Mock()
                namespace = dict(csv=csv, cv2=cv2, vision=vision, python=python, math=math, Path=Path,
                                 PoseCsvRecorder=PoseCsvRecorder, get_csv_path=get_csv_path,
                                 get_pose_template_csv_path=Mock(return_value=template_path),
                                 create_pose_template_csv=create_template,
                                 load_pose_templates=Mock(return_value=[]),
                                 match_pose_template=Mock(return_value=None),
                                 time=SimpleNamespace(monotonic_ns=Mock(side_effect=[x * 1000000 for x in clock])),
                                 mp=SimpleNamespace(Image=Mock(), ImageFormat=SimpleNamespace(SRGB=1)),
                                 get_pose_rotations=lambda pose: {joint: (0, 0, 0, None) for joint in ('l_sh', 'l_el', 'r_sh', 'r_el')},
                                 calculate_spine_rotations=lambda pose: (0, 0, 0, None),
                                 draw_landmarks_on_image=Mock(return_value=SimpleNamespace(shape=(100, 100, 3))),
                                 VideoPreview=Mock(return_value=preview))
                run = load_function('run', namespace, source='pose_analysis.py')
                with patch('builtins.open', return_value=output) as open_file:
                    run('model', source)
                open_file.assert_called_once_with(csv_path, mode='w', newline='')
                create_template.assert_called_once_with(template_path)
                vision.PoseLandmarkerOptions.assert_called_once()
                self.assertEqual(vision.PoseLandmarkerOptions.call_args.kwargs['num_poses'], 1)
                self.assertEqual([call.args[1] for call in detector.detect_for_video.call_args_list], expected)
                self.assertEqual(len(preview.frames), len(expected))
                self.assertTrue(preview.closed)
                rows = list(csv.reader(io.StringIO(output.getvalue())))
                self.assertEqual([int(row[1]) for row in rows[1:]], expected)


class WorldLandmarkTests(unittest.TestCase):
    def test_recording_stores_only_labeled_rotations_and_frame_timestamps(self):
        image_poses = [landmarks(0.1, 0.1), landmarks(0.2, 0.1)]
        world_poses = [landmarks(1.0, 0.9), landmarks(2.0, 0.9)]
        world_poses[1][23].visibility = 0.1
        result = SimpleNamespace(pose_landmarks=image_poses, pose_world_landmarks=world_poses)
        capture = Mock()
        capture.isOpened.side_effect = [True, True, False]
        capture.read.return_value = (True, object())
        capture.get.return_value = 10
        cv2 = Mock(CAP_PROP_POS_MSEC=0, COLOR_BGR2RGB=1, COLOR_RGB2BGR=2, WND_PROP_VISIBLE=3)
        cv2.VideoCapture.return_value = capture
        cv2.waitKey.return_value = 0
        cv2.getWindowProperty.return_value = 1
        detector = Mock()
        detector.detect_for_video.return_value = result
        vision = SimpleNamespace(PoseLandmarkerOptions=Mock(), RunningMode=SimpleNamespace(VIDEO=1),
                                 PoseLandmarker=SimpleNamespace(create_from_options=Mock(return_value=detector)))
        python = SimpleNamespace(BaseOptions=Mock(Delegate=SimpleNamespace(CPU=1, GPU=2)))
        output = OutputBuffer()
        calculated_rotations = []

        def calculate_rotations(pose):
            result = {joint: (pose[0].x, 0, 0, None)
                      for joint in ('l_sh', 'l_el', 'r_sh', 'r_el')}
            calculated_rotations.append(result)
            return result

        rotations = Mock(side_effect=calculate_rotations)
        preview = PreviewFactory()
        namespace = dict(csv=csv, cv2=cv2, vision=vision, python=python, math=math, Path=Path,
                         PoseCsvRecorder=PoseCsvRecorder, get_csv_path=get_csv_path,
                         get_pose_template_csv_path=Mock(return_value='pose_templates.csv'),
                         create_pose_template_csv=Mock(),
                         load_pose_templates=Mock(return_value=[{'pose_id': 'pose-a', 'name': 'Pose A'}]),
                         match_pose_template=Mock(return_value=SimpleNamespace(
                             pose_id='pose-a', score=83, cue='Raise your left arm')),
                         mp=SimpleNamespace(Image=Mock(), ImageFormat=SimpleNamespace(SRGB=1)),
                         get_pose_rotations=rotations,
                         calculate_spine_rotations=lambda pose: (
                             pose[0].x, pose[0].x + 10, pose[0].x + 20, None),
                         draw_landmarks_on_image=Mock(return_value=SimpleNamespace(shape=(100, 100, 3))),
                         VideoPreview=Mock(return_value=preview))
        run = load_function('run', namespace, source='pose_analysis.py')
        with patch('builtins.open', return_value=output):
            run('model', 'video')
        self.assertEqual(rotations.call_count, 1)
        self.assertEqual(len(result.pose_landmarks), 1)
        self.assertEqual(len(result.pose_world_landmarks), 1)
        rows = list(csv.reader(io.StringIO(output.getvalue())))
        self.assertEqual(len(rows), 2)
        header = rows[0]
        expected_rotations = [f'{joint}_{axis}'
                              for joint in ('l_sh', 'l_el', 'r_sh', 'r_el', 'spine')
                              for axis in ('yaw', 'pitch', 'roll')]
        self.assertEqual(header, ['frame', 'timestamp', *expected_rotations])
        self.assertEqual([int(row[0]) for row in rows[1:]], [1])
        self.assertEqual([int(row[1]) for row in rows[1:]], [10])
        self.assertTrue(all(len(row) == len(header) for row in rows[1:]))
        self.assertEqual([float(row[header.index('l_sh_yaw')]) for row in rows[1:]], [1.0])
        for column, values in (
            ('spine_yaw', ['1.0']),
            ('spine_pitch', ['11.0']),
            ('spine_roll', ['21.0']),
        ):
            self.assertEqual([row[header.index(column)] for row in rows[1:]], values)


        self.assertEqual(rotations.call_args_list,
                         [unittest.mock.call(world_poses[0])])
        draw_calls = namespace['draw_landmarks_on_image'].call_args_list
        self.assertEqual(len(draw_calls), 1)
        self.assertIs(draw_calls[0].args[1], result)
        self.assertEqual(draw_calls[0].args[2], [calculated_rotations[0]])
        self.assertFalse(draw_calls[0].args[3])
        self.assertEqual(draw_calls[0].args[4], [('pose-a', 0.83)])
        self.assertEqual(draw_calls[0].args[5], ['Pose A'])
        self.assertEqual(draw_calls[0].args[6], ['Raise your left arm'])
        self.assertEqual(draw_calls[0].args[7], [{'pose_id': 'pose-a', 'name': 'Pose A'}])
        namespace['load_pose_templates'].assert_called_once_with('pose_templates.csv')
        namespace['match_pose_template'].assert_called_once()
        self.assertEqual(len(preview.frames), 1)
        self.assertTrue(preview.closed)

    def test_low_visibility_considers_torso_landmarks_including_hips(self):
        world = landmarks(1.0, 0.9)
        world[11].visibility = 0.1
        world[23].visibility = 0.1
        result = SimpleNamespace(pose_world_landmarks=[world])
        capture = Mock()
        capture.isOpened.side_effect = [True, True, False]
        capture.read.return_value = (True, object())
        capture.get.return_value = 10
        cv2 = Mock(CAP_PROP_POS_MSEC=0, COLOR_BGR2RGB=1)
        cv2.VideoCapture.return_value = capture
        detector = Mock()
        detector.detect_for_video.return_value = result
        vision = SimpleNamespace(PoseLandmarkerOptions=Mock(), RunningMode=SimpleNamespace(VIDEO=1),
                                 PoseLandmarker=SimpleNamespace(create_from_options=Mock(return_value=detector)))
        python = SimpleNamespace(BaseOptions=Mock(Delegate=SimpleNamespace(CPU=1, GPU=2)))
        recorder = Mock()
        draw_landmarks = Mock(return_value=SimpleNamespace(shape=(100, 100, 3)))
        pose_rotations = {'l_sh': (None, None, None, None)}
        namespace = dict(cv2=cv2, vision=vision, python=python,
                         mp=SimpleNamespace(Image=Mock(), ImageFormat=SimpleNamespace(SRGB=1)),
                         PoseCsvRecorder=Mock(return_value=recorder), get_csv_path=Mock(return_value='pose.csv'),
                         get_pose_template_csv_path=Mock(return_value='pose_templates.csv'),
                         create_pose_template_csv=Mock(),
                         load_pose_templates=Mock(return_value=[]),
                         match_pose_template=Mock(return_value=('valid', 0.75)),
                         get_pose_rotations=Mock(return_value=pose_rotations),
                         calculate_spine_rotations=Mock(),
                         draw_landmarks_on_image=draw_landmarks,
                         VideoPreview=Mock(return_value=PreviewFactory()), math=math)
        run = load_function('run', namespace, source='pose_analysis.py')

        run('model', 'video')

        self.assertEqual(draw_landmarks.call_args.args[2], [pose_rotations])
        self.assertTrue(draw_landmarks.call_args.args[3])
        self.assertEqual(draw_landmarks.call_args.args[4], [None])
        recorder.write.assert_not_called()

    def test_renderer_uses_world_confidence_and_draws_the_existing_overlays(self):
        world = landmarks(1.0, 0.8)
        result = SimpleNamespace(pose_landmarks=[landmarks(0.1, 0.2)],
                                 pose_world_landmarks=[world])
        cv2 = Mock(FONT_HERSHEY_SIMPLEX=0, LINE_AA=0)
        draw_bone = Mock()
        rotations = {joint: (1.0, 2.0, 3.0, ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
                     for joint in ('l_sh', 'l_el', 'r_sh', 'r_el')}
        namespace = dict(cv2=cv2, np=SimpleNamespace(copy=lambda img: img), math=math,
                         calculate_spine_rotations=lambda pose: (0, 0, 25, None),
                         draw_bone=draw_bone, draw_world_skeleton=Mock())
        draw = load_function('draw_landmarks_on_image', namespace)
        draw(SimpleNamespace(shape=(100, 100, 3)), result, [rotations], False,
             [('pose-id', 0.875)])
        overlay_labels = [call.args[1] for call in cv2.putText.call_args_list]
        self.assertTrue(all('(0.80)' in label for label in overlay_labels
                            if 'MATCH ID:' not in label))
        self.assertTrue(any('Y:1.0 P:2.0 R:3.0' in call.args[1]
                            for call in cv2.putText.call_args_list))
        self.assertTrue(any('MATCH ID:pose-id SIM:0.88' in call.args[1]
                            for call in cv2.putText.call_args_list))
        self.assertEqual(cv2.circle.call_count, 6)
        self.assertEqual(draw_bone.call_count, 4)

    def test_low_hip_visibility_hides_spine_twist(self):
        world = landmarks(1.0, 0.9)
        world[23].visibility = 0.1
        result = SimpleNamespace(pose_landmarks=[landmarks(0.1, 0.9)],
                                 pose_world_landmarks=[world])
        cv2 = Mock(FONT_HERSHEY_SIMPLEX=0, LINE_AA=0)
        namespace = dict(cv2=cv2, np=SimpleNamespace(copy=lambda img: img), math=math,
                         calculate_spine_rotations=lambda pose: (0, 0, 25, None),
                         draw_world_skeleton=Mock())
        draw = load_function('draw_landmarks_on_image', namespace)
        rotations = {joint: (0, 0, 0, None) for joint in ('l_sh', 'l_el', 'r_sh', 'r_el')}
        draw(SimpleNamespace(shape=(100, 100, 3)), result, [rotations])
        self.assertFalse(any('SPINE ' in call.args[1] for call in cv2.putText.call_args_list))


class SinglePersonDetectionTests(unittest.TestCase):
    def test_extra_person_results_are_trimmed_together(self):
        first_landmarks = landmarks(0.1, 0.9)
        first_world = landmarks(1.0, 0.9)
        first_mask = object()
        result = SimpleNamespace(
            pose_landmarks=[first_landmarks, landmarks(0.2, 0.9)],
            pose_world_landmarks=[first_world, landmarks(2.0, 0.9)],
            segmentation_masks=[first_mask, object()])

        keep_first_pose = load_function('_keep_first_pose', {}, source='pose_analysis.py')
        keep_first_pose(result)

        self.assertEqual(result.pose_landmarks, [first_landmarks])
        self.assertEqual(result.pose_world_landmarks, [first_world])
        self.assertEqual(result.segmentation_masks, [first_mask])


class WorldSkeletonInsetTests(unittest.TestCase):
    @staticmethod
    def make_world_landmarks(visibility=1.0):
        points = []
        for index in range(33):
            points.append(SimpleNamespace(
                x=math.sin(index * 0.71) * 0.4,
                y=1.7 - index * 0.05,
                z=math.cos(index * 0.43) * 0.2,
                visibility=visibility))
        return points

    def setUp(self):
        self.connections = (
            (0, 1), (1, 3), (0, 2), (2, 4), (0, 5), (5, 7), (7, 9),
            (5, 6), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
            (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
            (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29),
            (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32),
            (28, 32))
        self.cv2 = Mock(LINE_AA=1)
        namespace = {'cv2': self.cv2, 'math': math, 'np': __import__('numpy'),
                     '_POSE_CONNECTIONS': self.connections}
        self.draw = load_function('draw_world_skeleton', namespace)
        self.world = self.make_world_landmarks()
        self.image = SimpleNamespace(shape=(480, 640, 3))

    def test_draws_upper_body_through_hips_in_top_right_without_panel(self):
        self.draw(self.image, self.world)

        grid_calls = self.cv2.line.call_args_list[:10]
        self.assertEqual(self.cv2.circle.call_count, 14)
        self.assertEqual(self.cv2.line.call_count,
                         sum(11 <= start <= 24 and 11 <= end <= 24
                             for start, end in self.connections) + 10)
        self.assertCountEqual([call.args[3] for call in grid_calls],
                              [(64, 64, 64)] * 8 + [(255, 0, 0), (0, 255, 0)])
        coordinates = [call.args[1] for call in self.cv2.circle.call_args_list]
        coordinates.extend(point for call in self.cv2.line.call_args_list
                           for point in call.args[1:3])
        self.assertTrue(all(x > 640 * 0.5 and y < 480 * 0.7
                            for x, y in coordinates))
        self.assertEqual({call[0] for call in self.cv2.mock_calls}, {'circle', 'line'})

    def test_grid_and_skeleton_inset_use_more_of_the_frame(self):
        self.draw(self.image, self.world)

        grid_points = [point for call in self.cv2.line.call_args_list[:10]
                       for point in call.args[1:3]]
        self.assertGreater(max(x for x, _ in grid_points) - min(x for x, _ in grid_points),
                           self.image.shape[1] * 0.28)

    def test_grid_line_thickness_scales_with_video_resolution(self):
        thicknesses = []
        for size in ((480, 640), (960, 1280)):
            self.cv2.reset_mock()
            self.draw(SimpleNamespace(shape=(*size, 3)), self.world)
            thicknesses.append(self.cv2.line.call_args_list[0].args[4])

        self.assertEqual(thicknesses, [1, 2])

    def test_grid_origin_and_hip_midpoint_stay_fixed_across_pose_changes(self):
        self.draw(self.image, self.world)

        original_grid = self.cv2.line.call_args_list[:10]
        original_hips = [self.cv2.circle.call_args_list[index].args[1]
                         for index in (12, 13)]

        shifted_upper_body = self.make_world_landmarks()
        for landmark in shifted_upper_body[11:23]:
            landmark.x += 1.0
        self.cv2.reset_mock()

        self.draw(self.image, shifted_upper_body)

        grid_calls = self.cv2.line.call_args_list[:10]
        hip_points = [self.cv2.circle.call_args_list[index].args[1]
                      for index in (12, 13)]

        self.assertEqual(len(grid_calls), 10)
        self.assertEqual(grid_calls, original_grid)
        self.assertEqual(hip_points, original_hips)
        self.assertCountEqual([call.args[3] for call in grid_calls],
                              [(64, 64, 64)] * 8 + [(255, 0, 0), (0, 255, 0)])
        grid_points = [point for call in grid_calls for point in call.args[1:3]]
        for axis in range(2):
            grid_center = sum(point[axis] for point in grid_points) / len(grid_points)
            hip_center = sum(point[axis] for point in hip_points) / len(hip_points)
            self.assertAlmostEqual(grid_center, hip_center, delta=1)

    def test_skeleton_scale_is_consistent_across_frames(self):
        connections = [(start, end) for start, end in self.connections
                       if 11 <= start <= 24 and 11 <= end <= 24]

        def left_upper_arm_length(world):
            self.cv2.reset_mock()
            self.draw(self.image, world)
            bone_calls = self.cv2.line.call_args_list[10:]
            arm_call = dict(zip(connections, bone_calls))[(11, 13)]
            start, end = arm_call.args[1:3]
            return math.dist(start, end)

        original_length = left_upper_arm_length(self.world)
        wider_pose = self.make_world_landmarks()
        wider_pose[24].x += 3

        self.assertAlmostEqual(left_upper_arm_length(wider_pose), original_length,
                               delta=1)

    def test_bone_color_transitions_from_red_to_green_with_endpoint_confidence(self):
        for landmark in self.world:
            landmark.visibility = 0.0
        self.world[12].visibility = self.world[14].visibility = 1.0
        self.world[11].visibility = self.world[13].visibility = 0.5

        self.draw(self.image, self.world)

        connections = [(start, end) for start, end in self.connections
                       if 11 <= start <= 24 and 11 <= end <= 24]
        bone_calls = self.cv2.line.call_args_list[10:]
        colors = {edge: call.args[3]
                  for edge, call in zip(connections, bone_calls)}
        self.assertEqual(colors[(11, 13)], (128, 128, 0))
        self.assertEqual(colors[(12, 14)], (0, 255, 0))
        self.assertEqual(colors[(23, 24)], (255, 0, 0))

    def test_missing_visibility_keeps_valid_landmarks_and_uses_low_confidence(self):
        for landmark in self.world:
            del landmark.visibility

        self.draw(self.image, self.world)

        self.assertEqual(self.cv2.circle.call_count, 14)
        bone_calls = self.cv2.line.call_args_list[10:]
        self.assertTrue(all(call.args[3] == (255, 0, 0) for call in bone_calls))

    def test_projection_is_translation_invariant_and_keeps_a_fixed_view(self):
        self.draw(self.image, self.world)
        original_lines = self.cv2.line.call_args_list[:]
        original_points = self.cv2.circle.call_args_list[:]
        translated_world = [SimpleNamespace(
            x=landmark.x + 3.2,
            y=landmark.y - 1.4,
            z=landmark.z + 2.7,
            visibility=landmark.visibility) for landmark in self.world]
        self.cv2.reset_mock()

        self.draw(self.image, translated_world)

        self.assertEqual(self.cv2.line.call_args_list, original_lines)
        self.assertEqual(self.cv2.circle.call_args_list, original_points)

    def test_head_face_and_below_hip_landmarks_are_not_rendered_or_projected(self):
        self.draw(self.image, self.world)
        original_lines = self.cv2.line.call_args_list[:]
        original_points = self.cv2.circle.call_args_list[:]

        for index, landmark in enumerate(self.world):
            if not 11 <= index <= 24:
                landmark.x, landmark.y, landmark.z = 1000 + index, -1000, 500
        self.cv2.reset_mock()

        self.draw(self.image, self.world)

        self.assertEqual(self.cv2.line.call_args_list, original_lines)
        self.assertEqual(self.cv2.circle.call_args_list, original_points)

    def test_renderer_draws_the_inset_for_each_world_pose(self):
        pose_landmarks = self.make_world_landmarks()
        result = SimpleNamespace(pose_landmarks=[pose_landmarks],
                                 pose_world_landmarks=[self.world])
        draw_inset = Mock()
        namespace = dict(
            cv2=Mock(FONT_HERSHEY_SIMPLEX=0, LINE_AA=0),
            np=SimpleNamespace(copy=lambda frame: frame),
            math=math,
            calculate_spine_rotations=lambda _pose: (None, None, None, None),
            draw_bone=Mock(),
            draw_world_skeleton=draw_inset)
        draw = load_function('draw_landmarks_on_image', namespace)

        rotations = {joint: (None, None, None, None)
                     for joint in ('l_sh', 'l_el', 'r_sh', 'r_el')}
        draw(self.image, result, [rotations])

        draw_inset.assert_called_once_with(self.image, self.world)


class RotationLabelTests(unittest.TestCase):
    @staticmethod
    def render(pose_count=1, hidden_torso=False, frame_width=640, frame_height=320,
               low_visibility=False):
        world_poses = [landmarks(index + 1, 0.8 if index == 0 else 0.6)
                       for index in range(pose_count)]
        if hidden_torso:
            world_poses[0][23].visibility = 0.1
        cv2 = Mock(FONT_HERSHEY_SIMPLEX=0, LINE_AA=0)
        namespace = dict(cv2=cv2, np=SimpleNamespace(copy=lambda frame: frame), math=math,
                         calculate_spine_rotations=lambda pose: (
                             pose[0].x * 10, pose[0].x * 20, pose[0].x * 30, None),
                         draw_world_skeleton=Mock(),
                         )
        draw = load_function('draw_landmarks_on_image', namespace)
        image_poses = [landmarks(index + 0.1, 0.9) for index in range(pose_count)]
        detection_result = SimpleNamespace(pose_landmarks=image_poses,
                                           pose_world_landmarks=world_poses)
        pose_rotations = [{
            'l_sh': (pose[0].x, 2, 3, None),
            'l_el': (pose[0].x + 10, 12, 13, None),
            'r_sh': (pose[0].x + 20, 22, 23, None),
            'r_el': (pose[0].x + 30, 32, 33, None),
        } for pose in world_poses]
        draw(SimpleNamespace(shape=(frame_height, frame_width, 3)), detection_result,
             pose_rotations, low_visibility)
        labels = [call.args[1] for call in cv2.putText.call_args_list
                  if call.args[5] == (255, 255, 255)]
        positions = [call.args[2] for call in cv2.putText.call_args_list
                     if call.args[5] == (255, 255, 255)]
        return labels, positions, cv2.putText.call_args_list

    def test_labels_are_ordered_at_top_left_for_only_the_first_pose(self):
        labels, positions, calls = self.render(pose_count=2)
        self.assertEqual(len(labels), 5)
        self.assertTrue(labels[0].startswith('L SHOULDER (0.80) Y:1.0 P:2.0 R:3.0'))
        self.assertTrue(labels[4].startswith('SPINE (0.80) Y:10.0 P:20.0 R:30.0'))
        self.assertFalse(any('POSE 2' in label for label in labels))
        self.assertTrue(all(0 <= x < 50 and 0 < y < 320 for x, y in positions))
        self.assertEqual(len({x for x, _ in positions}), 1)
        self.assertEqual([y for _, y in positions], sorted(y for _, y in positions))
        self.assertEqual(len(calls), 10)
        self.assertEqual(calls[0].args[5], (0, 0, 0))
        self.assertEqual(calls[1].args[5], (255, 255, 255))
        self.assertEqual(calls[0].args[2], calls[1].args[2])

    def test_torso_label_is_omitted_when_world_hip_visibility_is_low(self):
        labels, _, _ = self.render(hidden_torso=True)
        self.assertEqual(len(labels), 4)
        self.assertFalse(any('SPINE ' in label for label in labels))

    def test_multiple_pose_labels_fit_a_small_frame(self):
        labels, positions, _ = self.render(pose_count=2, frame_width=100, frame_height=100)
        self.assertEqual(len(labels), 5)
        self.assertTrue(all(0 <= x < 100 and 0 < y < 100 for x, y in positions))

    def test_rotation_label_font_scales_with_video_resolution(self):
        _, _, small_calls = self.render(frame_width=640, frame_height=480)
        _, _, large_calls = self.render(frame_width=1280, frame_height=960)
        small_label = next(call for call in small_calls
                           if call.args[1].startswith('L SHOULDER')
                           and call.args[5] == (255, 255, 255))
        large_label = next(call for call in large_calls
                           if call.args[1].startswith('L SHOULDER')
                           and call.args[5] == (255, 255, 255))

        self.assertEqual(large_label.args[4], small_label.args[4] * 2)
        self.assertEqual(large_label.args[6], small_label.args[6] * 2)

    def test_low_visibility_warning_scales_with_video_resolution(self):
        def render_warning(width, height):
            cv2 = Mock(FONT_HERSHEY_SIMPLEX=0, LINE_AA=0)
            cv2.getTextSize.return_value = ((100, 20), 0)
            namespace = dict(cv2=cv2, np=SimpleNamespace(copy=lambda frame: frame),
                             math=math, draw_world_skeleton=Mock())
            draw = load_function('draw_landmarks_on_image', namespace)
            result = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
            draw(SimpleNamespace(shape=(height, width, 3)), result, [], True)
            return cv2.putText.call_args

        small_warning = render_warning(640, 480)
        large_warning = render_warning(1280, 960)

        self.assertEqual(large_warning.args[4], small_warning.args[4] * 2)
        self.assertEqual(large_warning.args[2][1], small_warning.args[2][1] * 2)
        self.assertEqual(large_warning.args[6], small_warning.args[6] * 2)


class StatusOverlayTests(unittest.TestCase):
    @staticmethod
    def render(low_visibility=False, pose_names=None, pose_matches=None, pose_cues=None):
        cv2 = Mock(FONT_HERSHEY_SIMPLEX=0, LINE_AA=0)
        cv2.getTextSize.return_value = ((100, 20), 0)
        namespace = dict(cv2=cv2, np=SimpleNamespace(copy=lambda frame: frame),
                         math=math, draw_world_skeleton=Mock())
        draw = load_function('draw_landmarks_on_image', namespace)
        result = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
        draw(SimpleNamespace(shape=(320, 640, 3)), result, [], low_visibility,
             pose_matches, pose_names, pose_cues)
        return [call.args[3] for call in cv2.rectangle.call_args_list]

    def test_low_visibility_uses_red_background(self):
        self.assertIn((255, 0, 0), self.render(low_visibility=True))

    def test_corrective_cue_uses_yellow_background(self):
        colors = self.render(pose_names=[''], pose_cues=['Raise your left shoulder'])
        self.assertIn((255, 255, 0), colors)

    def test_matched_pose_and_good_alignment_use_green_background(self):
        colors = self.render(pose_names=['Exercise'], pose_matches=[('pose', 1.0)],
                             pose_cues=['Good alignment'])
        self.assertEqual(colors, [(0, 255, 0), (0, 255, 0)])


class MissingArmLandmarkTests(unittest.TestCase):
    @staticmethod
    def make_landmarks(offset=0):
        return [SimpleNamespace(x=offset + index, y=offset + index + 1,
                                z=offset + index + 2, visibility=1.0)
                for index in range(33)]

    def setUp(self):
        self.previous = {}
        self.reuse = load_function('_reuse_missing_arm_landmarks',
                                   {'copy': __import__('copy'), 'math': math},
                                   source='pose_analysis.py')

    def test_missing_joint_reuses_previous_position_and_keeps_low_confidence(self):
        normalized = self.make_landmarks()
        world = self.make_landmarks(100)
        detection = SimpleNamespace(pose_landmarks=[normalized],
                                    pose_world_landmarks=[world])
        self.reuse(detection, self.previous)

        normalized = self.make_landmarks(200)
        world = self.make_landmarks(300)
        normalized[13].visibility = 0.1
        world[13].visibility = 0.1
        detection = SimpleNamespace(pose_landmarks=[normalized],
                                    pose_world_landmarks=[world])
        self.reuse(detection, self.previous)

        self.assertEqual(detection.pose_landmarks[0][13].x, 13)
        self.assertEqual(detection.pose_world_landmarks[0][13].x, 113)
        self.assertEqual(detection.pose_world_landmarks[0][13].visibility, 0.1)

    def test_new_valid_joint_position_refreshes_the_cached_position(self):
        initial = SimpleNamespace(pose_landmarks=[self.make_landmarks()],
                                  pose_world_landmarks=[self.make_landmarks(100)])
        self.reuse(initial, self.previous)

        updated_normalized = self.make_landmarks(200)
        updated_world = self.make_landmarks(300)
        updated_normalized[13].x = 42
        updated_world[13].x = 142
        updated = SimpleNamespace(pose_landmarks=[updated_normalized],
                                  pose_world_landmarks=[updated_world])
        self.reuse(updated, self.previous)

        missing_normalized = self.make_landmarks(400)
        missing_world = self.make_landmarks(500)
        missing_normalized[13].visibility = 0.1
        missing_world[13].visibility = 0.1
        missing = SimpleNamespace(pose_landmarks=[missing_normalized],
                                  pose_world_landmarks=[missing_world])
        self.reuse(missing, self.previous)

        self.assertEqual(missing.pose_landmarks[0][13].x, 42)
        self.assertEqual(missing.pose_world_landmarks[0][13].x, 142)

    def test_absent_joint_reuses_position_and_is_marked_unavailable(self):
        initial = SimpleNamespace(pose_landmarks=[self.make_landmarks()],
                                  pose_world_landmarks=[self.make_landmarks(100)])
        self.reuse(initial, self.previous)

        normalized = self.make_landmarks(200)
        world = self.make_landmarks(300)
        normalized[13] = None
        world[13] = None
        detection = SimpleNamespace(pose_landmarks=[normalized],
                                    pose_world_landmarks=[world])
        self.reuse(detection, self.previous)

        self.assertEqual(detection.pose_landmarks[0][13].x, 13)
        self.assertEqual(detection.pose_world_landmarks[0][13].x, 113)
        self.assertEqual(detection.pose_world_landmarks[0][13].visibility, 0.0)


if __name__ == '__main__':
    unittest.main()
