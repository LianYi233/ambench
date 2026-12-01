# Force-aware Pi0.5 (compliant lemon)

This branch adds two measured lemon-filtered contact-force magnitudes (left,
right, in N) to the existing EE-local state.  It does not implement force
feedback control, change actuator targets, add force action dimensions, or
alter the physics, prompt, success criteria or action execution horizon.

- Before normalization/tokenization: original state 8 -> 10 (append F_L, F_R).
- Physical actions stay H50 x 8; existing OpenPI internal 32D padding unchanged.
- Same 80-episode / 23120-frame / 20Hz compliant dataset. No re-export needed.
- Recompute separate state/action normalization statistics. Upstream Pi0.5
  quantile normalization and discrete tokenization are retained, so forces
  above training quantiles saturate in the tokenizer. This does not constitute
  an explicit collision response.
- Missing or nonfinite forces are errors; zero is a valid measured force.
- Keep the pinned ext/openpi gitlink and the A100's local baseline config intact.
  The Python extension wraps the existing data transforms and trainer.
- Uses the existing local pi05_am_bench_lemon_compliant config on the A100,
  including its optimizer and LR schedule, requires batch 8, seed 0,
  BF16, H50 and original base weights, sets training steps to 10000.
- Final-only save gates the original trainer's checkpoint calls at step 10000.
  No intermediate recovery checkpoint is produced. Baseline trainer is unchanged.

## A100

Do not reset the locally modified submodule. Switch the parent repo branch,
keeping the existing virtual environment, local OpenPI config and dataset.
If Git reports conflicting local edits, inspect them; do not force checkout.

```bash
cd ~/ambench
git fetch origin force_aware
git switch -c force_aware --track origin/force_aware
cd ext/openpi
source .venv/bin/activate
export OPENPI_DATA_HOME=/data/models/openpi
export HF_HOME=/data/wyn/cache/huggingface
export HF_LEROBOT_HOME=/data/datasets/AMBench/lemon
export JAX_PLATFORMS=cpu
mkdir -p ~/ambench/logs
set -o pipefail
CUDA_VISIBLE_DEVICES="" python -u ../../scripts/force_aware/run.py norm 2>&1 | tee ~/ambench/logs/force_aware_norm.log
CUDA_VISIBLE_DEVICES="" python -u ../../scripts/force_aware/run.py check
```

Only after the CPU check passes, start training on free GPUs:
```bash
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  ../../scripts/force_aware/run.py train \
  2>&1 | tee ~/ambench/logs/compliant-force-aware-fullft-10000-seed0.log
```

Output under the existing checkpoint base directory:
pi05_am_bench_lemon_compliant_force_aware/compliant-force-aware-fullft-10000-seed0/10000.

## Serving

Use a free GPU/port (stop only your previous service if it occupies that GPU).
From the same activated A100 checkout:
```bash
CUDA_VISIBLE_DEVICES=3 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 \
  python -u ../../scripts/force_aware/run.py serve --port 8003
```

Forward port 8003 to localhost:18003 on the simulation workstation. On the
4090 checkout switch to this branch (do not overwrite local edits), activate
AM-Bench, and use the same compliant evaluation protocol with the additional
--force-aware flag. Set AMBENCH_GRIPPER_CONTACTS=1 so live sensor observations
are available. The client verifies server metadata; baseline evaluations
omit --force-aware. Keep --ee-only, H25, 20 Hz, 30 rollouts and seed 2000.
No force controller or Agent is enabled.

The CPU check compares real transformed samples against the original
baseline, verifies force-sensitive tokens and action/normalization shapes.
Run it before starting a full training job. No simulator, training or
integration run has been performed merely by committing these files.
