0	nose	17	left_pinky
1	left_eye_inner	18	right_pinky
2	left_eye	19	left_index
3	left_eye_outer	20	right_index
4	right_eye_inner	21	left_thumb
5	right_eye	22	right_thumb
6	right_eye_outer	23	left_hip
7	left_ear	24	right_hip
8	right_ear	25	left_knee
9	mouth_left	26	right_knee
10	mouth_right	27	left_ankle
11	left_shoulder	28	right_ankle
12	right_shoulder	29	left_heel
13	left_elbow	30	right_heel
14	right_elbow	31	left_foot_index
15	left_wrist	32	right_foot_index
16	right_wrist		

# Joint rotation conventions

`pose_processing.py` calculates these rotations from MediaPipe world landmarks. Image-space landmarks are still used only to place the overlays.

## Reference frame and neutral pose

The root frame is built from the shoulder and hip landmarks. Its X axis points from the subject's right shoulder toward the left shoulder, Y points upward from the hip midpoint to the shoulder midpoint, and Z completes a right-handed frame. The T-pose reference has each upper arm pointing outward from the torso: left arm along `+X`, right arm along `-X`. Bone-local Y follows the bone, local X follows side-specific depth, and local Z follows torso-up. The neutral forearm hand direction is `+torso-Y` (thumb minus pinky).

Shoulder angles compare the measured upper-arm orientation with this neutral frame. Elbow angles compare the forearm orientation relative to its measured upper arm with the neutral parent-relative orientation. A shortest-arc rotation aligns an upper arm to its measured direction; because a single bone vector cannot reveal twist around that bone, upper-arm twist is intentionally estimated as zero relative to that alignment. Forearm twist uses the pinky-to-thumb direction. If that direction is missing, non-finite, or parallel to the forearm, the shortest-arc parent-frame fallback is used.

Spine angles compare the measured torso frame with a pelvis reference frame. The pelvis X axis follows the right-to-left hip axis projected onto the horizontal plane, pelvis Y is world-up, and pelvis Z completes the right-handed frame. The torso frame uses the shoulder axis and hip-to-shoulder direction, so the resulting yaw, pitch, and roll describe the torso orientation relative to this pelvis reference; roll carries the shoulder twist around the spine axis.

## Euler angles and invalid poses

Angles are degrees from the decomposition `R = Rz(yaw) @ Rx(pitch) @ Ry(roll)` (Z-X-Y order). At gimbal lock, roll is set to zero and the equivalent yaw is retained. Euler values are one representation of a rotation, not unique anatomical joint angles; use the documented convention when comparing or retargeting them.

A torso or bone with invalid or degenerate geometry has unavailable angles. The image overlay displays `--` and omits that bone box. CSV angle fields are blank for unavailable values; this avoids recording fabricated zero rotations.

## CSV output

The detection-result CSV records `frame` and `timestamp`, followed by the four shoulder/elbow rotation triplets and `spine_yaw`, `spine_pitch`, and `spine_roll`. Video output is saved beside the source as `<stem>_data.csv`; webcam output is saved as `webcam.csv`.

A separate pose-label template uses `pose_id` and `name` in place of `frame` and `timestamp`, followed by the same rotation columns. `pose_analysis.py` reads `pose_templates.csv` once at startup; if it does not exist, a header-only file is created for manual labels.

## Live pose feedback

The matcher requires visible shoulders, elbows, wrists and hips and complete, finite arm and torso rotations. Incomplete CSV rows remain usable for offline angle comparisons. Give each pose a distinct arm position. A template with a blank name is a rest pose.

Recognition compares 3D upper-arm directions in the torso frame and forearm directions relative to each upper arm. Finger-derived forearm roll has a weight of 0.15. A candidate must be within 32 degrees RMS across the four bones and within 60 degrees on each. Different pose IDs within 2 degrees of the best RMS are ambiguous. Uncertain frames receive no grade.

Form starts at 100. Each arm segment can lose 15 points, torso lean 25 and shoulder turn relative to the pelvis 15. Deductions increase linearly from zero to the cap over 6 to 51 degrees for arm errors, 7 to 30 for lean and 10 to 45 for turn. The largest deduction determines the coaching cue. References within 10 degrees of upright use vertical as the lean target. Other poses retain their recorded incline. Keep the camera level.

These are heuristic thresholds. The shoulder and hip midpoints estimate overall torso alignment. They cannot reveal curvature along the spine or establish whether an exercise is medically safe.

## Guide and exercise results

The blue dashed skeleton in the 3D inset reconstructs the matched template from its rotations. It uses the detected person's torso, shoulder and arm lengths and anchors the guide at the hip midpoint. The guide contains the torso and arms because the templates do not record leg or hand positions. It is hidden when no reliable match is available.

A recognized rest pose enables one repetition. The next recognized named pose starts that repetition. A different named pose does not start another repetition until rest is recognized again. Unrecognized frames do not count as rest. Each repetition's score is the mean of its recognized frames. The results window shows the average of each template's repetitions and a general score averaged across all repetitions, with each repetition weighted equally. Poses observed before the first recognized rest are not counted. Multiple detected people are not combined into the session counter.
