# CBAG-2D · Single-regrasp pilot on BranchHarvesting

The original 196 runs are calibration only. The new experiment compares a direct
pull with one optional, pre-pull regrasp on the same fruit and branch. Initial
poses use the scripted reference from the X-Z scan. This isolates the contact
decision from visual localization. All changes are confined to new scripts.

## Run on the simulation workstation

```bash
cd ~/AMBench/ambench
git switch active_grasp_agent
git pull --ff-only origin active_grasp_agent
source ~/AMBench/activate_ambench.sh
bash scripts/intrinsic_coupling/cbag2d_launch.sh smoke run
```

The launcher fits the model on CPU from
`~/AMBench/outputs/intrinsic_coupling/branch-xz-v1/response/` if needed.
It reads `response_dataset.json` and the 196 original `trajectory.csv` files.
The v1 videos are unnecessary. To use the exported diagnostic table instead,
run this command once before starting the smoke stage, with the CSV at the
specified location.

```bash
bash scripts/intrinsic_coupling/cbag2d_launch.sh smoke fit \
  "$HOME/AMBench/outputs/intrinsic_coupling/branch-cbag2d-v1" \
  "$HOME/AMBench/lemon_xz_trials.csv"
```

The output root defaults to `~/AMBench/outputs/intrinsic_coupling/branch-cbag2d-v1`.
Use the same third argument for all stages when selecting an alternate root.
The fourth argument accepts a v1 response directory or the exported CSV. Each
root has one frozen fit. Changing code, calibration or a plan requires a fresh
root to avoid mixing results.

| Stage | Design | Trials | Purpose |
| --- | --- | ---: | --- |
| smoke | Seed 7800, near (−20, 0) and far (−50, −15), six methods | 12 | Check direct pull, reopening, retry motion, telemetry and video |
| boundary | 28 positions × near/far × seeds 7801, 7806 | 112 | Independent direct pulls, finer boundaries and positive X |
| eval | 10 positions × near/far × seeds 7904, 7905, 7906 × six methods | 360 | 60 matched comparisons per method on held-out layouts |

Check the smoke videos and `smoke/summary.json` for initialization, camera and
retry problems. Preserve unsuccessful pulls. A single case can be selected
with `BRANCH_CASE=cbag2d-smoke-far-fixed_forward-x-50mm-z-15mm-s7800` before
the smoke command. Unset the variable for a complete stage.

```bash
bash scripts/intrinsic_coupling/cbag2d_launch.sh boundary run
bash scripts/intrinsic_coupling/cbag2d_launch.sh eval run
```

Run one command at a time. Each trial starts a fresh Isaac process on GPU 0.
All three 30 fps views are retained in outcome directories. Check free disk
space before launching. A repeat of the same command validates and skips
completed cases, including failures and protected aborts. Interrupted cases
without a summary are rerun from a fresh scene. A failed verification stops
the launcher with the case ID. Keep the logs and investigate before resuming.

Replace `run` with `plan` to validate all URDF paths on CPU only, or with
`analyze` to replay decisions and retention checks after a complete stage.
The `pack` mode reruns analysis and writes `cbag2d_<stage>.tar.gz` at the root,
including the fit, logs, summaries and traces, excluding the videos.

```bash
bash scripts/intrinsic_coupling/cbag2d_launch.sh smoke pack
bash scripts/intrinsic_coupling/cbag2d_launch.sh boundary pack
bash scripts/intrinsic_coupling/cbag2d_launch.sh eval pack
```

## Complete the X-Z boundary grid

After the 112 boundary trials, run the [supplemental scanner](cbag2d_grid/README.md)
from the repository root. It verifies the original trajectories and runs only
the 21 remaining X-Z positions at both distances and on both original layouts.
The 84 additional direct pulls use GPU 0 and keep their own plan and outputs
under `boundary_fill84/`. Repeat the same command to resume.

```bash
bash scripts/intrinsic_coupling/cbag2d_grid/run_grid.sh run
```

Use `plan` for CPU preflight or `plot` to redraw the available batches without
starting Isaac Lab. Open `boundary_fill84/figures/explore.html` for individual
outcomes. Neither the calibration records nor the held-out policy comparisons
contribute to this grid.

## Protocol

The nominal X target is relative to the original end-effector approach target.
Z is relative to the fruit collision bounding-box center. Both use mm.
The boundary positions comprise X in {−45, −40, −35} at Z in {−15, 0, 15},
X in {−40, −20, 0} at Z in {−25, −20, 20, 25}, X in {5, 10} at Z in
{−15, 0, 15}, and a reference at (−20, 0). Evaluation positions are locked in
`cbag2d_plan.EVALUATION`. The boundary sample is excluded from fitting. The
positive-X and intermediate points explicitly probe extrapolation. This pilot
deliberately overrepresents difficult positions and has only three evaluation
layouts. Report each layout separately alongside the paired totals.

At step 624 the first closure finishes. Only the weaker finger's net force,
force balance and opening over the last 0.15 s, plus the known base distance
group, enter the decision. Filtered fruit contact, absolute fruit position,
initial commanded offsets, simulator success, seed and future pull measurements
remain outside this interface. The original protection limits remain active
throughout the episode.

| Method | Action after first closure |
| --- | --- |
| open_loop | Direct pull |
| force_gate | Below 1 N, reopen and retry at the same position |
| fixed_forward | Below 1 N, reopen and advance 10 mm |
| cbag_1d | Score direct pull and shifts of ±15 mm in Z |
| cbag_2d | Score direct pull and eight neighbors with ΔX in {−10, 0, 10} and ΔZ in {−15, 0, 15} |
| cbag_flight | Same choices with a penalty for high estimated pull motor demand |

The two threshold methods pull immediately at or above 1 N. This threshold
was selected after inspecting calibration. The 1D ablation uses the same
2D posterior as the other CBAG methods and restricts which actions can be
chosen. All retries use a 0.4 s release, 0.8 s retreat, 0.6 s shift,
1.5 s approach, 0.1 s align and 0.6 s closure. Then each method performs
the common 1.5 s pull and 1 s hold, unless interrupted by a guard. An episode
takes 7.7 s or 11.7 s of simulation time. Diagonal motion has greater displacement
than a single-axis shift. Compare retry counts, time and motor use as well as retention.

The posterior uses equal mass on the 49 calibration cells within a distance
group and a Gaussian kernel per layout with bandwidths 0.15 N, 0.10 and 1 mm.
A Beta(0.25, 0.25) prior smooths the measured cell rates. Actions shift this
distribution by whole cells. The expected utility deducts 0.04 for a retry.
The flight variant also deducts 0.2 times the mean clipped excess of the
calibration pull motor peak above 90%, normalized by 10 percentage points.
Here a recorded motor saturation step means at least one motor reached 99%
of its configured limit. The score uses zero utility for unsupported target
cells and records the covered posterior mass. These weights are pilot settings.
An empty closure can be position-ambiguous even when a preferred action exists.

## Outputs and checks

- `fit/model.json` contains the frozen full fit. `offline_summary.json` and
  `offline_actions.csv` use leave-one-layout-out lookup. Adjacent cells came
  from separate resets. Same-position retries reuse the first outcome and
  missing target cells stay unlabelled. Common-support counts are exploratory
  and cannot measure a real regrasp.
- Each stage writes `plan.json`, `trials/<id>/`, `videos/`, `logs/`,
  `summary.json`, `trial_summary.csv`, `video_index.csv` and `xz_cells.csv`.
  Each trial stores first/final observations, the decision, execution flags,
  pull-specific peaks, geometry, trajectory and video paths.
- Retention requires strict grasp, bilateral fruit contact for the final
  0.3 s, ≥20 mm pullback and >20 mm final anchor separation. Separation is
  a detachment proxy. Invalid starts are excluded. Guard stops count as
  protocol noncompletion with null physical labels. The paired comparison
  uses scenes shared by all methods and reports gains and losses against
  direct pull. Use `summary.json` → `paired_vs_open_loop` → `protocol`.
- CPU regression checks from the repository root use the following command.

```bash
export PYTHONPATH="$PWD/source/ambench:${PYTHONPATH:-}"
python -m unittest discover -s scripts/intrinsic_coupling -p 'test_cbag2d*.py'
python scripts/intrinsic_coupling/test_branch_xz.py
```
