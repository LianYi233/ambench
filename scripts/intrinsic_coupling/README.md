# Intrinsic aerial-manipulation coupling: two physical probes

This branch adds isolated scripts, not changes to VLA training/eval. Both
experiments use the existing FA-Hexa model, arm actuators, gripper, lemon
attachment (10 N/10 Nm), compliant K=5000 D=10, strict grasp proxy (0.3 s),
120 Hz simulation. No VLA, no A100, no wind, injected force, action/observation
noise or aerodynamic wall/ground effect. Rotor saturation is ENABLED (23 N
per rotor), to model finite control authority. The fixed root is a genuine
PhysX fixed articulation (verified via is_fixed_base), not per-step pose
teleportation; no flight wrench is applied in the fixed condition. Floating
uses the existing independent 6-DOF PID with constant base pose reference.
These experiments intentionally isolate independent hover + arm control,
not the original VLA whole-body IK controller.

## Setup (4090 only)

    cd ~/AMBench/ambench
    source ~/AMBench/activate_ambench.sh
    bash scripts/intrinsic_coupling/launch.sh plan
    bash scripts/intrinsic_coupling/launch.sh smoke
    bash scripts/intrinsic_coupling/launch.sh run

`plan` computes and validates reference trajectories from the real URDF,
without launching Isaac Sim. `smoke`: 7+6=13 trials (one repeat per
condition). `run`: 35+60=95 trials. Each group is a separate simulator
process, so fixed-root topology and spawn location are never changed live.
Only GPU0 is used. Completed trial summaries are reused after restarting
the same launcher. Use a NEW output directory if changing the protocol.
The launcher stops on implementation/calibration failures, but NOT on
failed grasps. Smoke output is separate from formal output.

## Experiment 1: endogenous base response

Place robot at (0,0,1) m, well away from the wall/fruit. Initial reference
EE x=0.30 m relative to base. Compare static hold vs x=0.45, 0.65, 0.80 m
extension with slow (2 s) and fast (0.8 s) minimum-jerk trajectories; same
2 s settle and 4 s measurement window. Five repeats per condition. No
fruit contact. Record base/EE tracking errors, joint position tracking,
rotor utilization/saturation, and all per-step signals. Same initial
state in repeats; deterministic repeat runs are not independent scenario
samples. Inspect actual base response even if grasp/control succeeds.

## Experiment 2: common-workspace approach, close, detach

Same robot and same precomputed world-frame reference path within each
fixed/floating pair. Base-to-fruit horizontal distances 0.65/0.82/0.99 m;
base z=1.0 m, fruit x=1.92 m, y=0, z=1.30 +/- 0.02 m determined by seed.
Ten paired heights (2000-2009) per distance, no distracting limes. The
original scripted expert's nominal grasp offset is used: EE link
x=fruit_x-0.17, z=fruit_z+0.035, identity orientation. Pre-approach is
0.12 m back, pullback 0.15 m. Same timing, close commands and joint
targets across fixed/floating groups. Use only four arm joints; common
fixed-base IK and dense interpolation validated against URDF, runtime
checks joint limits, initial actual USD vs URDF FK, base topology/pose
and fruit placement. Kinematic feasibility does NOT certify collision
freedom or successful detachment. Never discard failed trials to make a
group look better; use smoke to calibrate protocol before formal tests.
If the fixed baseline has a floor effect, report it and revise protocol
for both groups rather than claiming a floating-base effect.

Reach at closure: end of open alignment stage, EE-link position error
<=2 cm and orientation error <=5 deg relative to nominal grasp pose.
Valid grasp: original strict AM-Bench criterion (geometric co-motion
and 0.3 s stable grasp; proxy, not direct break-joint measurement).
Report P(G|R) from intersection, not G/R unless G is a subset of R.
Contact force threshold 0.1 N is diagnostic only. We also record actual
fruit position, gripper width, contact force, joint/EE/base states for
failure diagnosis. The experiment ends after pull/retain, not delivery.

## Results

Default root: ~/AMBench/outputs/intrinsic_coupling/{smoke-v1,formal-v1}.
plan.json, trials/<case>/trajectory.csv and summary.json, group_summary.csv,
trial_summary.csv, grasp_paired.csv, summary.json, motion_summary.{png,pdf},
grasp_summary.{png,pdf}, paired_far_first_seed.png, logs/*.log.
The analysis script requires every planned trial, and uses paired
environment seeds. Figures use measured data only; no invented trends.

    bash scripts/intrinsic_coupling/launch.sh analyze
    bash scripts/intrinsic_coupling/launch.sh analyze ~/AMBench/outputs/intrinsic_coupling/smoke-v1

Runtime tested on user's Isaac Sim only after smoke. No claim that
floating must be worse: good low-level compensation may prevent a gap.
These probes identify intrinsic coupling and grasp feasibility under
independent hover. A coordinated whole-body controller is a subsequent
ablation, not included in these two experiments.
