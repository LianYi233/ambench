# CBAG: Contact Belief-Guided Aerial Grasping

CBAG is a contact-belief guided recovery policy for floating-base aerial
manipulation. It estimates a latent relative grip height from successive
contact observations and selects bounded regrasp actions using predicted
retention, information gain and movement cost. The current implementation
is a one-dimensional force/proprioception pilot, not a full visual VLA policy.

New branch active_grasp_agent, based on intrinsic_coupling commit
32660bea7783b789afe69696e56ff72a5d1b0487. All previous v3/v4 files and
source locks unchanged.

## Related work and implementation distinctions

AgenticTactileVLA (https://github.com/eliizavetas/agentic-tactile-vla,
reviewed commit 00fa8f8beb532d866c9efb416de5bb5a3983d9ec):
ExecutionSupervisor, ClosureDetector, ContactDetector, FingerCorrector,
verdict, mode selector, bridge authority-transition interface. Their code
is MIT except Apache-derived bridge. We use original code here, not copy
vendor files. Their five monitored flexion channels and device-specific
motor effort cannot transfer directly to the two-finger FA-Hexa. CBAG assesses contact after closure and chooses spatial regrasp actions
rather than per-finger preload. It preserves flight PID and Center-Pose
control during recovery. The published core is reconstructed
from the paper and has not been rerun on original hardware.

DA-GRD (https://arxiv.org/abs/2609.29065): abstract describes a weighted
planar object belief and task-grasp-relevant probing, stopping once an
executable grasp is shared by hypotheses. The original full method was
not accessible at review time. Here a different, original 1-D latent
relative-height likelihood is used, not a reproduction of DA-GRD.
No visual input yet, no VLA inference or hardware deployment. This is a
scripted-reference, force/proprioception-only mechanism test.

## Stage 1: response, 48 forced-pull trials

Near/far x slow/fast x two new seeds 7400/7401. Use the archived signed
v3 boundary conditions. Negative boundary: forced regrasp offsets
0,+12,+24,+36 mm; positive: 0,-12 mm. Every case closes, reopens,
retreats, shifts, reapproaches, closes, and performs the original pull
even if the frozen contact gate rejects. Zero is a same-position retry
control, not an un-retried baseline. These sign-directed choices are
diagnostic interventions only; they are not online agent choices.
No fruit pose used for online decisions (the scripted initial reference
and offline geometric labels are simulator-assisted).

The analysis writes response_cells.csv, response_summary.json,
response_curves.png and response_model.json if at least 40 paired valid
trials, both outcomes and sufficient coverage of all six sign/shift cells.
Inspect response_summary before running pilot. In particular,
reject_but_retained measures whether the previous gate was too strict.

## Stage 2: pilot, 96 independent trials

24 paired scene/reference conditions: near/far x slow/fast x
negative/zero/positive x two new seeds 7500/7501. Four methods:
- Center-Pose (center_pose): unconditional nominal pull (no retry)
- Center-Retry (center_retry): original two fixed +/-12 mm retries with frozen gate
- CBAG-Frozen (center_frozen): model-based candidate ranking after first
  observed closure, then fixed ranking; no later belief update
- CBAG (center_agent): same model, same candidates and same gate, but update
  belief from every observed closure and rerank candidates.

The identifiers in parentheses are stable machine-readable mode keys;
all reports and plots use the method labels. CBAGSupervisor is the
implementation class; ActiveGraspSupervisor is a compatibility alias.

Both model-based methods select from -36..36 mm in 6 mm resolution,
exclude previously tried positions, and use at most 2 additional
closures. Candidate paths and all transitions are checked for FK
continuity and joint-speed limits offline. Infeasible lattice is a
hard planning error, not a silently excluded trial. Stage 2 shares the
calibrated v4 gate with the fixed baseline: improvements isolate
action selection rather than simultaneously changing termination.
A gate-passing closure triggers the same pull; otherwise probe or abort
when budget is exhausted. This does NOT solve the gate false rejection
problem by assumption; response data provide evidence for later changes.

## Model

Estimate empirical contact-feature means/variances and local smoothed
joint gate-pass + retained probability from the forced response scan.
Ground-truth fruit bbox height is used only as an OFFLINE training label.
Latent initial center relative height has uniform prior on -48..48 mm
(2 mm hypothesis resolution). Online observation = actual relative
grip-center displacement + measured min force, balance, bilateral
fraction and width. No true fruit position, initial signed bias, test
seed or label enters Agent input. Use a tempered Gaussian likelihood
with noise floors and shrink unsupported height predictions to broad
priors. Rerank each feasible candidate by expected joint pass-retained
proxy + 0.2 normalized information gain over 3 contact categories -
0.05 normalized movement distance. Fixed coefficients are pilot choices,
not validated optimal. Predicted probabilities are empirical proxies,
not calibrated safety or grasp guarantees. A separate retained-only
probability is logged. No online parameter learning, no LLM.

## Run (GPU0 only)

    cd ~/AMBench/ambench
    git fetch origin
    git switch -c active_grasp_agent --track origin/active_grasp_agent
    source ~/AMBench/activate_ambench.sh
    python scripts/intrinsic_coupling/test_active_grasp_agent.py
    bash scripts/intrinsic_coupling/cbag_launch.sh response

After inspecting response_summary.json and response_model.json:

    bash scripts/intrinsic_coupling/cbag_launch.sh pilot

Default output: ~/AMBench/outputs/intrinsic_coupling/cbag-v1
Existing v3 confirm and v4 calibrate archives remain required. Same
command resumes for matching source hashes. The naming refactor changes
agent source hashes, so the new default root keeps earlier plans/results
untouched. If response/pilot was already run before the rename, preserve
that directory and use the pre-rename commit d378f461f246f4bebb180dc3f46eb516adca0180
(e.g. in a separate worktree) to resume or analyze those results. The
existing v3/v4 calibration remains compatible; do not recalibrate merely
for the naming change. To build without running, pass output root and plan as
second and third arguments. GRIP_GROUP=far-center_probe runs just that
response group. Preserve old source-locked results on updates.

Pilot logs supervisor_decisions with posterior, entropy, candidate scores
and selected actions, and writes agent_pilot_summary.json, mode_summary,
paired_summary, attempt_summary and agent_pilot_by_bias.png. Offline
analysis replays each agent decision from the recorded permissible inputs
and checks executed action identity. Compare active vs frozen primarily;
also compare fixed and no-retry. Two seed blocks are a mechanism pilot,
not independent evidence for broad generalization. Later add cameras,
action-conditioned outcome prediction, VLA chunk arbitration and fresh
inference only after these physical results are validated.
