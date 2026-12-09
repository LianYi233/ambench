# BranchHarvesting V1: rigid local branch and breakable fruit peduncle

Independent task BranchHarvesting-Am-FAHexa-Abs-PID-Direct-v0. No original
LemonHarvesting/v3/v4/CBAG file is modified. This is a scene-validation
prototype, not a two-dimensional CBAG policy or an RL training task.

## Geometry and physics

Reuses the real lemon asset and FA-Hexa robot. Three local cylinder
collision bodies: main branch diameter 70 mm, length 560 mm; lateral
branch diameter 28 mm, connecting the main branch to the upper stalk
endpoint; green peduncle diameter 7 mm, length 50 mm (configurable
25--100 mm). The main branch is behind the fruit and offset laterally.
The fruit hangs below the stem, not on a planar wall. No foliage or
flexible branch mechanics in V1. All three cylinders are kinematic and
collidable. They meet geometrically; they are not a flexible branch
articulation. The lower stem endpoint is constrained to the fruit's
upper measured bbox point with a breakable PhysX fixed joint. Fruit
keeps the original mass 0.05 kg and compliant contact K=5000 D=10.
Break force 10 N / break torque 10 Nm from the old task are provisional,
not measured biological peduncle properties. Stem remains on the branch
when fruit separates. The contact between stem and fruit is disabled
by the joint while connected.

The actual composed lemon rigid-body frame is aligned before physics
starts, joint anchors and body frames checked, then both poses are reset
to their already-authored values. Each trial starts a fresh Isaac process.
Do not reuse a broken attachment or reconstruct joints during reset;
the task explicitly rejects second reset until a later verified reset
implementation exists. Runtime reports geometric anchor separation
rather than claiming a direct PhysX break event. Existing strict grasp
label plus final bilateral contact, pullback >=20 mm and final anchor
separation >20 mm define the new retained-grasp diagnostic.

Robot-to-branch contact sensors filter robot rigid bodies against each
branch segment and stem; reported sums are magnitudes of per-filter
normal-force resultants, not contact-point forces or joint reactions.
Keep all branch collision and failed-grasp outcomes. Initialization
failures are logged separately using a no-motion fruit/anchor displacement
guard. No wall is spawned.

## Smoke: 14 trials, three actual camera streams per case

Near layout fruit root (1.88,0,1.27), Far layout (1.96,0,1.33); nominal
base x kept as in v4 (1.27/0.93) so actual separations are 0.61/1.03 m.
Nominal trajectory retains original EE x offset -170 mm and z offset
+35 mm. Height error for other trials is relative to the actual lemon
bbox center; depth error is relative to nominal approach (not to the
fruit centroid). Center-Pose correction only for floating base. Each
layout: 4-second open hold; nominal fixed/floating; shallow -60 mm;
low -44 mm and high +44 mm relative height; combined -45 mm depth and
-34/+34 mm height. 7 cases/layout. These are diagnostic conditions,
not independently randomized full factorial data. All feasible nominal
paths validated by existing URDF IK and interpolation/speed checks.
Full collision safety must be checked in simulation, not inferred from IK.

## Run (GPU0, existing Isaac Lab env)

    cd ~/AMBench/ambench
    git switch active_grasp_agent
    git pull --ff-only origin active_grasp_agent
    source ~/AMBench/activate_ambench.sh
    export PYTHONPATH="$PWD/source/ambench:${PYTHONPATH:-}"
    python scripts/intrinsic_coupling/test_branch_scene.py
    BRANCH_CASE=branch-near-nominal-floating bash scripts/intrinsic_coupling/branch_launch.sh smoke
    bash scripts/intrinsic_coupling/branch_launch.sh smoke

The first command runs one nominal scene only. The full command resumes
verified completed trials, runs the remaining fresh scenes and summarizes
them. Output ~/AMBench/outputs/intrinsic_coupling/branch-harvesting-v1/smoke.
Every trial: scene_camera.mp4 (wide), branch_camera.mp4 (close side view),
ee_camera.mp4 (wrist), geometry.json, trajectory.csv, summary.json.
Global output branch_smoke_summary.json, scene_trials.csv, logs/.
For planning only append the result root and plan; analyze similarly.
If source changes, use a fresh output root, not a modified old plan.

Before collecting 196 X-Z response trials, inspect nominal/hold videos
and all collision results, confirm geometry, anchors, stable nominal
extraction, and implement/validate efficient multi-episode reset or
budgeted fresh processes. Do not use the 1-D wall response model as a
calibrated branch model. The 2-D depth/height scan and policy learning
will be added after validation. No VLA inference, no retraining, no
learned 2-D response and no real-hardware deployment in this stage.
