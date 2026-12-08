# E2: boundary contact-quality validation (72 trials)

This is the second proposed small experiment, not the 840-trial formal
study. No original v4 source is modified: the already validated
grip_run.py, grip_control.py, geometry and 20-trial calibration are reused.
The v3 confirm archive and v4 calibrate directory must still exist.

    cd ~/AMBench/ambench
    git switch intrinsic_coupling
    git pull --ff-only origin intrinsic_coupling
    source ~/AMBench/activate_ambench.sh
    bash scripts/intrinsic_coupling/grip_boundary_launch.sh

Uses GPU0 only. Output:
~/AMBench/outputs/intrinsic_coupling/grip-center-feedback-v4/boundary

Two distances (0.65, 0.99 m), two approach times (1.5, 0.6 s), three
archived offsets per distance/speed (Near -45, 0, +19; Far -43, 0, +17 mm
in the current archive), two independent seeds 7300 and 7301. Each of 24
matched conditions runs center_pose, center_repeat, center_retry.
The original 0.15 s contact gate is copied at full precision from the
existing contact_calibration.json; its archived source hashes, eligible
trial IDs and recomputed calibration values must agree. No threshold
is adjusted using boundary outcomes. All new paths are validated by the
existing offline planner. Center-repeat retries at 0 mm; center-retry
tries +12/-12 mm for even seed and -12/+12 mm for odd seed; both may
stop at first accepted contact or abort after two extra attempts.
Center-pose always executes original pull regardless of gate.

**Gate prediction** is scored ONLY on center_pose (no gate action):
pass and retained=TP; pass and failed=FP; reject and retained=FN;
reject and failed=TN. A successful regrasp is not a label for the initial
grasp. Report both all valid center_pose trials and complete matched
triplets. Primary policy comparison is retained grasp rate of center_retry
minus center_repeat; also report paired recovery and loss relative to
center_pose, actual triggered retries, aborts, and elapsed time.
Use the existing v4 strict/retained criteria, pre-motion reset guard,
and complete-case matched exclusion. Two seed blocks are too few for
strong statistical generalization; report descriptive counts by seed
and bias sign, not a claim of statistical significance.

Plan only:
    bash scripts/intrinsic_coupling/grip_boundary_launch.sh "$HOME/AMBench/outputs/intrinsic_coupling/grip-center-feedback-v4" plan

Restart same command to resume. Optional GRIP_GROUP=far-center_retry
runs a single 12-case group then exits before analysis. To reanalyze:
    bash scripts/intrinsic_coupling/grip_boundary_launch.sh "$HOME/AMBench/outputs/intrinsic_coupling/grip-center-feedback-v4" analyze

Outputs: boundary_summary.json, mode_summary.csv, paired_summary.csv,
gate_diagnosis.csv, attempt_summary.csv (including measured preclosure
center vs fruit height for each attempt), trial_summary.csv,
boundary_overview.png/pdf, boundary_gate_quality.png,
boundary_retry_attempts.png and individual raw trajectories.
Do not overwrite smoke/calibrate/formal; new planning/analysis sources
are separately hashed. If the gate has false rejections or retry does
not help, retain the findings and develop a subsequent independent
calibration/validation split. Do not retune the gate on these same
held-out outcomes and present that as prospective performance.
