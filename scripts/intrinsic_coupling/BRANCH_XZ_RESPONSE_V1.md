# Branch X-Z response v1

This is the 196-case response-calibration experiment, not a completed
CBAG-2D policy. All original branch smoke, wall, v3/v4 and CBAG files
remain unchanged. Reuse the already validated BranchHarvesting task,
Center-Pose compensation and strict retained-grasp diagnostic.

## Grid and labels

X = -60,-50,-40,-30,-20,-10,0 mm relative to original nominal approach;
Z = -45,-30,-15,0,15,30,45 mm relative to the fruit collision bbox center.
Near/far nominal base references, two fresh deterministic fruit layouts
(seed 7700 and 7701, shared across distances), slow 1.5s approach.
49 x 2 x 2 = 196. All trials use a fresh Isaac process, no reuse of a
broken peduncle attachment. Plan all URDF paths and validate speeds first.
Keep all completed successes and failures. No old contact-quality gate
prevents pull; only simulation protection can terminate an episode.
Guard: robot-branch resultant-force sum >=10 N in one step or >=5 N
for six consecutive steps (0.05s). These are provisional simulation
diagnostics, NOT calibrated material or hardware safety limits. On
collision abort save the actual truncated trajectory and videos, no
claim that the unexecuted pull physically would have failed.
Initialization failures remain separately labelled and excluded from
both task-rate denominators. Do not retry based on grasp outcome.

Every video is recorded during the original trial, at 30 fps, not a
subsequent replay. Three cameras: wide scene, close branch and wrist.
After the writer closes, move files into videos/true, videos/false or
videos/invalid_init, e.g.
branchxz-near-x+0mm-z+0mm-s7700_true_branch_camera.mp4
branchxz-far-x-60mm-z+45mm-s7701_false_ee_camera.mp4
A protected abort has _false_collision_abort_ in its filename.
Invalid initialization has _invalid_init_, not a false grasp label.
The true/false tag is the actual task outcome under the scan protocol
(including a false abort); physical_retention_label is null for aborts.
An index CSV maps every case and camera to the relative path.

## Run on 4090, GPU0

    cd ~/AMBench/ambench
    git switch active_grasp_agent
    git pull --ff-only origin active_grasp_agent
    source ~/AMBench/activate_ambench.sh
    export PYTHONPATH="$PWD/source/ambench:${PYTHONPATH:-}"
    python scripts/intrinsic_coupling/test_branch_xz.py
    BRANCH_CASE=branchxz-near-x+0mm-z+0mm-s7700 bash scripts/intrinsic_coupling/branch_xz_launch.sh response
    bash scripts/intrinsic_coupling/branch_xz_launch.sh response

Requires original branch-harvesting-v1/smoke/plan.json and its summary;
override SMOKE_PLAN if stored elsewhere. The first single-case run
preplans the entire grid once and verifies a representative trial.
Resume the same command; verified results are skipped. Source changes
require a fresh result root. All videos are local; no A100 or neural
network training. The 196 fresh launches and 588 videos cost additional
time and disk; check df -h on the output filesystem.

Output: ~/AMBench/outputs/intrinsic_coupling/branch-xz-v1/response/
plan.json, logs/, trials/<id>/{summary.json,geometry.json,trajectory.csv},
videos/{true,false,invalid_init}/, xz_response_summary.json, xz_cells.csv,
trial_summary.csv, video_index.csv, response_dataset.json and heatmaps
xz_response_{all,near,far}.{png,pdf}.

The response dataset separates simulator-only labels (true relative
grip height/depth, fruit-filtered contact, branch collision, actual
retention) from causal online-observable inputs (total per-finger
normal-force resultant, width, contact onset/duration and base state).
A real sensor does not provide object-ID-filtered forces automatically.
No model is fit yet. Review coverage, false/true regions, confounding
contact and aborts before training the 2D likelihood and designing
held-out multi-step CBAG-2D vs frozen/latest/rule baselines.
