"""Recognize upper-body poses separately from grading their execution."""
import math
from dataclasses import dataclass

from pose_io import RECORDED_JOINTS, _finite_angle


@dataclass(frozen=True)
class PoseAssessment:
    pose_id: str
    score: int
    cue: str


def _difference(a, b):
    return abs((a - b + 180) % 360 - 180)


def _direction(angles, side=0):
    """Apply Rz @ Rx @ Ry to the rest bone (+/-X for shoulders, Y otherwise)."""
    yaw, pitch, roll = map(math.radians, angles)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    if side:
        cr, sr = math.cos(roll), math.sin(roll)
        return (side * (cy * cr - sy * sp * sr),
                side * (sy * cr + cy * sp * sr), -side * cp * sr)
    return -sy * cp, cy * cp, sp


def _angle(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return math.degrees(math.acos(max(-1, min(1, dot))))


def _target(template, joint):
    return tuple(_finite_angle(template['rotations'].get(f'{joint}_{axis}'))
                 for axis in ('yaw', 'pitch', 'roll'))


def _arm_errors(current, template):
    errors = []
    for joint in RECORDED_JOINTS:
        target = _target(template, joint)
        if None in target:
            return None
        left = joint.startswith('l')
        side = 'left' if left else 'right'
        sign = (1 if left else -1) if joint.endswith('sh') else 0
        actual = _direction(current[joint], sign)
        goal = _direction(target, sign)
        error = _angle(actual, goal)
        if sign:
            up = (0, 1, 0)
            elevation = _angle(actual, up) - _angle(goal, up)
            if abs(elevation) > 8:
                action = 'Raise' if elevation > 0 else 'Lower'
                cue = f'{action} your {side} arm'
            else:
                cue = f'Check your {side} upper arm direction'
        else:
            # Forearm roll comes from the fingers and is less reliable than bend.
            twist = _difference(current[joint][2], target[2])
            error = math.hypot(error, 0.15 * twist)
            bend = _angle(actual, (0, 1, 0)) - _angle(goal, (0, 1, 0))
            if abs(bend) > 8:
                action = 'Straighten' if bend > 0 else 'Bend'
                cue = f'{action} your {side} elbow'
            else:
                cue = f'Check your {side} forearm rotation'
        errors.append((error, cue))
    return errors


def _grade(arms, spine, target):
    # Treat nearly upright recordings as upright. Preserve deliberate inclines.
    vertical = (0, -1, 0)
    goal = _direction(target)
    upright = _angle(goal, vertical) <= 10
    lean = _angle(_direction(spine), vertical if upright else goal)
    twist = _difference(spine[2], target[2])
    # Each check has a noise allowance, a range to full penalty and a point cap.
    checks = [(error, 6, 45, 15, cue) for error, cue in arms]
    checks.extend([
        (lean, 7, 23, 25, 'Bring your shoulders over your hips' if upright
         else 'Check your torso angle'),
        (twist, 10, 35, 15, 'Check your shoulder turn relative to your hips'),
    ])
    penalties = [(weight * min(1, max(0, (error - allowance) / span)), cue)
                 for error, allowance, span, weight, cue in checks]
    largest, cue = max(penalties, key=lambda item: item[0])
    score = round(100 - sum(points for points, _ in penalties))
    return score, cue if largest >= 2 else 'Good alignment'


def assess_pose(rotations, spine_rotations, templates):
    """Withhold live feedback for incomplete, distant or ambiguous matches."""
    current = {joint: tuple(map(_finite_angle, rotations.get(joint, ())[:3]))
               for joint in RECORDED_JOINTS}
    spine = tuple(map(_finite_angle, spine_rotations[:3]))
    if any(len(values) != 3 or None in values for values in (*current.values(), spine)):
        return None

    candidates = []
    for template in templates:
        arms = _arm_errors(current, template)
        target = _target(template, 'spine')
        if not arms or None in target:
            continue
        errors = [error for error, _ in arms]
        rms = math.sqrt(sum(error ** 2 for error in errors) / len(errors))
        if rms <= 32 and max(errors) <= 60:
            candidates.append((rms, template['pose_id'], arms, target))
    if not candidates:
        return None
    best, pose_id, arms, target = min(candidates, key=lambda item: item[0])
    if any(other != pose_id and distance - best < 2
           for distance, other, _, _ in candidates):
        return None
    return PoseAssessment(pose_id, *_grade(arms, spine, target))


def compare_sparse_templates(rotations, spine_rotations, templates):
    """Legacy angle-only comparison for partial CSV data, never used for live grades."""
    current = {**rotations, 'spine': spine_rotations}
    best = None
    for template in templates:
        errors = []
        for joint in (*RECORDED_JOINTS, 'spine'):
            for value, goal in zip(current.get(joint, ()), _target(template, joint)):
                value = _finite_angle(value)
                if value is not None and goal is not None:
                    errors.append(_difference(value, goal))
        if errors:
            similarity = 1 - sum(errors) / (180 * len(errors))
            if best is None or similarity > best[1]:
                best = template['pose_id'], similarity
    return best
