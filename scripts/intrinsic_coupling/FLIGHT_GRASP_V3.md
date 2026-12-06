# Flight-induced grasp error v3

Two experiments: fine vertical grasp boundary scan; independent static versus
dynamic correction. Use the existing 4090 IsaacLab environment, GPU0 only.
No VLA, external disturbance, change to PID, or change to contact/success
criteria. Keep v1 and v2 result directories unchanged.

## Commands

    cd ~/AMBench/ambench
    git switch intrinsic_coupling
    git pull --ff-only origin intrinsic_coupling
    source ~/AMBench/activate_ambench.sh
    python scripts/intrinsic_coupling/test_flight_v3.py
    bash scripts/intrinsic_coupling/flight_launch.sh smoke
    bash scripts/intrinsic_coupling/flight_launch.sh fine
    bash scripts/intrinsic_coupling/flight_launch.sh confirm

Smoke: far, two approach speeds, offsets -42/0/+20 mm, 4 modes, 1 seed (24).
Fine: near/far (0.65/0.99 m), slow/fast (1.5/0.6 s), 15 offsets
(-46,-44,-42,-40,-38,-36,-34,0,+12,+14,+16,+18,+20,+22,+24 mm),
3 new height seeds 6100-6102, fixed/floating = 360.
Confirm: both distances, both speeds, two signed fixed-only boundary
midpoints and zero, 10 held-out height seeds 6200-6209, fixed/floating/
static/dynamic = 480. The first 50% crossing is bracketed from zero on
each side, with interpolation for width/center. Disconnected/censored
curves are flagged, not forced into an interval. Confirmation selects
midpoint of the fixed bracket, not a floating failure. Both signed
boundaries are kept even when correction reduces success.

If a boundary is not bracketed finely, inspect curves and optionally run
the predeclared wider scan for both modes (same scan seeds; separate output):

    bash scripts/intrinsic_coupling/flight_launch.sh fine-wide
    FINE_STAGE=fine-wide bash scripts/intrinsic_coupling/flight_launch.sh confirm

If the wider scan still cannot resolve the fixed boundary or it is
disconnected, confirm stops for protocol review rather than inventing
a boundary. A separate new result root is necessary to change an already
created confirm plan. Do not treat fine-wide as independent of fine.

## Matched correction
Static requests +3.6 mm (frozen from v2); dynamic requests the negative
measured-base-pose-induced vertical error of the nominal arm reference.
Both use the same nominal-frame vertical DLS mapping (also penalizing
x/y and orientation changes), limits, damping, temporal filter and
command-rate bounds. Corrections are inactive in settle, active during
prepare through retain. Same original biased reference is used for
evaluation. No additional lemon position, contact oracle or future
trajectory is used by the correction. Dynamic is vertical-only here
to isolate state conditioning, not full 6-DOF IK or bilateral coordination.
Both requested and realized joint-command vertical shift are recorded,
as are clipping/rate-limiting and actual tracking error. A fixed static
3.6 mm is not an optimized state-conditioned baseline.

## Outputs
~/AMBench/outputs/intrinsic_coupling/flight-grasp-error-v3/{smoke,fine,confirm}
Each contains plan.json, logs, per-trial trajectory.csv and summary.json.
fine: boundary_curves.{png,pdf}, boundary_intervals.{png,pdf},
boundary_intervals.csv, boundary_shift.csv.
confirm: correction_grasp_rates.{png,pdf}, correction_overview.{png,pdf},
correction_mechanism.{png,pdf}.
All: trial_summary.csv, cell_summary.csv, paired_summary.csv,
mode_summary.csv, flight_grasp_summary.json.

Primary correction endpoint: dynamic minus static mean absolute vertical
tracking error at closure, measured against the same commanded reference
(including the imposed bias), with bootstrap and two-sided sign-flip
over seed blocks. Negative favors dynamic. Signed grasp rates and outcome
disagreement with the fixed group are secondary; the latter is not
a measure of task success. The negative and positive boundaries may
have opposing changes. Contact-established, final bilateral retention,
drop proxy (lost bilateral contact and fruit fell >10 cm) and actual
fruit displacement are reported without redefining strict valid grasp.
The study is a scripted physical probe with small height variation, not
evidence of VLA improvement or generalization to arbitrary objects.

Smoke/scan are descriptive. The 10 confirm height seeds, not the 480
correlated trials, are the independent blocks. No forced conclusion
that floating must be worse or dynamic must win. No phase-specific
correction/VLA integration yet; those are follow-up tests.

Restart same command to reuse completed trials. Source and plan hashes
guard against mixed results. Third argument plan or analyze runs only
that step. Simulator runtime must pass smoke before full experiments.
