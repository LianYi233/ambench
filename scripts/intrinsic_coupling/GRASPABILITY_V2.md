# Graspability v2: tolerance boundary and base-motion correction

Run on 4090 only. No VLA checkpoint, external disturbance, wind, or change
to the strict AM-Bench grasp criterion, contact material, original PID,
or arm drive gains. Reuse the validated v1 physical fixed/free root runner.
The prior v1 outputs remain unchanged.

## Protocol
- Common fixed-base IK for every reference (including biased commands),
  same reference trajectory per fixed/floating/compensated triplet.
- Horizontal base-to-fruit distances 0.65 / 0.82 / 0.99 m.
- Vertical grasp-command offsets -60/-40/-20/-10/0/+10/+20/+40/+60 mm,
  not physical disturbances. Real target placement remains identical in
  a matched pair; only the reference grasp height changes. We restrict
  offsets to the common X-Z plane of the four-joint FA-Hexa arm.
- Approach 0.12 m in 1.5 or 0.6 s, minimum jerk. Same 0.1 s alignment
  dwell for all conditions (shorter than v1's 0.5 s). The pull and close
  phases are unchanged. The slow/fast comparison therefore controls dwell.
- Same compliant K5000 D10, saturation, strict co-motion 0.3 s, no limes.
- Pilot uses seeds 3000-3001 (two different fruit heights) in each cell;
  confirmation uses independent 4000-4009. Repeated conditions of a seed
  are correlated; uncertainty is clustered by seed.

## Run

    cd ~/AMBench/ambench
    source ~/AMBench/activate_ambench.sh
    bash scripts/intrinsic_coupling/grasp_launch.sh smoke
    bash scripts/intrinsic_coupling/grasp_launch.sh pilot
    bash scripts/intrinsic_coupling/grasp_launch.sh confirm

Smoke: far only, 2 speeds, -40/0/+40 mm, 1 seed, 3 modes = 18 trials.
Pilot: 3 distances x 2 speeds x 9 offsets x 2 seeds x 2 modes = 216.
Confirm: 3 distances x 2 speeds x (zero and two signed boundaries) x
10 seeds x 3 modes = 540. Boundary selection is automatic, uses **only
fixed-base pilot outcomes** and is locked in confirm/plan.json. Walk from
zero in either sign until the first fixed success rate <=0.5; choose the
midpoint of that interval. If no drop occurs, select the outer sampled
point and label the boundary censored. If the nominal fixed baseline is
below 50%, stop and calibrate both groups. Confirm all prespecified cells,
including ones where floating performs equally or better.
Use a new output root for changes; do not overwrite the primary plan.
Restart the same command to skip completed trials. Optional third argument
plan or analyze executes just that step. If the default smoke fails due
to a simulator/API/IK issue, correct it before collecting data; failed grasps
are real observations, not implementation failures.

## Compensation intervention
Third group uses the same nominal (possibly biased) reference as the
floating group. Current measured base pose is used to transform the
nominal EE goal into the actual base frame, then a bounded damped
least-squares arm correction is applied. It cannot cancel all 6-DOF
base errors with a four-joint arm, uses no additional fruit pose, contact
oracle or success label, and does not alter the base reference/PID.
This is base-to-arm feedforward compensation, NOT full bilateral or
active whole-body coordination.

## Analysis
Output: ~/AMBench/outputs/intrinsic_coupling/graspability-v2/{smoke,pilot,confirm}.
Each plan and trial CSV/summary is retained. graspability_cells.csv,
graspability_paired.csv, graspability_trials.csv, graspability_summary.json,
graspability_curves.{png,pdf}, graspability_mechanism.png. Pilot additionally
graspability_map.{png,pdf}, pilot_tolerance_slices.csv (integrated success
probability across a one-dimensional sampled bias range, not 2-D area).

The pre-closure 'reach_at_close' in v1/v2 is tracking the **commanded**
reference (which is intentionally biased in v2). Extra
reach_nominal_at_close compares actual EE pose to the unbiased nominal
expert pose. Neither is a proof of contact/physical impossibility.
Valid grasp is the unchanged latched strict criterion, and final
bilateral contact is a separate diagnostic, not a redefined success.
The position-error decomposition at closure separates commanded bias,
base translation/rotation, joint motion and remaining FK/model mismatch;
contact diagnostics distinguish no/single-sided/short/sustained contact
after closure. A sensor pattern alone does not prove dropping.

Primary confirmatory contrast: fixed minus floating strict grasp rate
on the balanced nonzero challenge cells. Zero-offset controls and the
compensation contrast are separately reported. Bootstrap resamples whole
seed blocks; an exact two-sided seed-block sign-flip test is provided
under exchangeability. Ten distinct scene-height seeds are a small
sample; generalization to other scenes, objects and VLA requires further
validation. Smoke/pilot are descriptive. A nonpositive gap, all-success,
or all-failure boundary is a valid result, not a reason to discard data.
No claim about VLA failure causation follows from oracle scripted tests
alone. Simulator runtime still requires the user's smoke test.
