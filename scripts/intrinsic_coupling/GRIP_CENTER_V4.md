# Grip-center and contact feedback v4

Separate physical probe; the existing v3 and video scripts remain unchanged.
Run only on the 4090 (GPU0). No VLA retraining, no changes to flight PID,
gripper gains, compliant lemon material, or original AM-Bench strict label.

## Geometry
Parse the real FA-Hexa binary STL collision mesh and URDF transforms.
The distal flat inside surface at x=19..114 mm, z=-13..13 mm in mesh frame
is clipped and area-averaged. Its local reference is about 66.5 mm from
each finger link origin; the symmetric gripper midpoint is about 146.5 mm
from ee_link, unlike the configured 180 mm tool tip. At every time step
transform both pad reference points by actual finger-link world poses and
average them. Validate runtime USD collider bounds and reset geometry.
Measure fruit center using its collision bounding box in the rigid-body
frame, not its root origin or center of mass. Neither point is the actual
contact patch. Actual contact normals/positions/torques are not claimed.
The fruit geometry and pose are for diagnostics only.

## Modes
fixed, floating, dynamic_z (existing v3), center_z (same vertical DLS
with geometry-center FK), center_pose (local-frame position/orientation
compensation for grip center, least squares over feasible arm DOFs),
center_repeat and center_retry (same center_pose and same contact gate).
Four-joint arm cannot cancel arbitrary six-axis errors. Record actual
center error, pose error, simultaneous filtered finger forces, force
balance, pad separation, fruit relative displacement/rotation.

## Feedback and matched retries
At the end of the 0.6-s closure, summarize the last 0.15 s. Gate uses
median simultaneous min force, median min/max force ratio, bilateral
contact fraction and finger width. Calibrate on independent zero-bias
nominal center_pose runs (7100..7104) using only successful retained
grasps; require >=12 and >=3 per stratum. Freeze lower-tail thresholds
before formal. The smoke gate is provisional, not used in formal.

A failed gate triggers release at the existing pose, open retreat,
vertical shift at pregrasp pose, reapproach and reclose. At most two
additional attempts. center_repeat repeats zero shift with identical
durations. center_retry tries +12/-12 mm (or reverse, counterbalanced
by seed parity) relative to original reference. Force magnitudes do
not identify height direction; this is contact-gated bounded search,
not direct tactile localization. Both retry groups stop at the first
accepted contact or abort without pulling after two failed retries.
All planned trajectories and speeds are checked with fixed-base IK.
No true fruit position, true detachment, future info or success label
is used in online gating. Reopening after weak contact can still
dislodge the fruit; aborts/failures count. Additional time is reported.

## Run
    cd ~/AMBench/ambench
    git switch intrinsic_coupling
    git pull --ff-only origin intrinsic_coupling
    source ~/AMBench/activate_ambench.sh
    python scripts/intrinsic_coupling/test_grip_v4.py
    bash scripts/intrinsic_coupling/grip_launch.sh smoke
    bash scripts/intrinsic_coupling/grip_launch.sh calibrate
    bash scripts/intrinsic_coupling/grip_launch.sh formal

Smoke: far/slow, original v3 negative, zero and positive offsets, 7 modes,
one seed =21. Calibration: near/far, slow/fast, zero offset, 5 seeds,
center_pose only =20. Formal: near/far, slow/fast, all 3 locked v3 confirm
offsets per stratum, 10 held-out seeds 7200..7209, 7 modes =840.
The archived v3 confirm plan is required; do not regenerate it.
No fresh selection from outcomes. GPU simulation uses source-locked
plans, distinct v4 output and resume by trial ID. Use a new output root
if protocol/geometry changes. Diagnostic geometry checks may stop on
USD collision-layout differences instead of silently assuming correctness.

## Initialization and analysis
After reset, reject if fruit root mismatch >=3 mm or fruit moves >20 mm
or finger force >0.1 N in the two-second no-command-motion settle.
Repeat same seed up to 3 resets; save rejected traces/events. If still
invalid, label INVALID_INIT, not grasp failure. Exclude entire matched
case from primary comparison when any mode invalid; report exclusions
and guard counts. This guard defines pre-motion invalidity, not proof
of a joint bug. No post-settle outcomes are discarded.

Primary retained grasp = original latched strict label + final 0.3 s
bilateral contact + final pullback >=20 mm + pull executed. Original
strict grasp is reported separately, and retained metric is stricter,
not directly interchangeable with v3. Fruit pullback is a proxy for
extraction, not measured joint break. Slip/rotation diagnostics use
relative pose while final-attempt bilateral contact is detected, not
proof of frictional slip. Primary spatial retry comparison center_retry
vs center_repeat; compare both with center_pose for retry cost/benefit.
Do not claim a positive effect before held-out results.

Output:
    ~/AMBench/outputs/intrinsic_coupling/grip-center-feedback-v4/
Each stage has locked plan, logs/group-geometry.json, trial_summary.csv,
and individual trajectory.csv/summary.json. Calibration adds
contact_calibration.json. Smoke/formal add grip_center_summary.json,
mode_summary.csv, paired_summary.csv, cell_summary.csv,
grip_center_overview.{png,pdf}, grip_contact_relation.png.
Offline tests and Isaac runtime checks must pass locally; no physical
robot controller deployment or VLA integration yet.

## Troubleshooting missing trial after Isaac initialization

The launcher checks a group completion marker and each planned summary before
continuing; Kit returning zero is not sufficient. Python exceptions are flushed
and saved to logs/GROUP-failure.txt before simulator cleanup. Inspect the
[GEOMETRY START], [COLLIDER BOUNDS m] and [FINGER GEOMETRY] messages.
Run one group first using:

    GRIP_GROUP=far-center_pose bash scripts/intrinsic_coupling/grip_launch.sh smoke

After updating source, preserve/rename the previous smoke directory or use a
fresh result root; source hashes are deliberately strict. A genuine USD/URDF
geometry mismatch remains a hard error, not a silently relaxed check.
