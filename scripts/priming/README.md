# Aerial Action Priming (AM-Bench)

Based on the existing force_aware branch and the original PrimingVLA
implementation at LianYi233/PrimingVLA commit
9079660d67af57a7b4b5d5a7077a57dc2508f08e.

The aerial embodiment has a moving camera and coupled flight/manipulation.
This first experiment tests whether action-only temporal preparation improves
adaptation to those observations. It does NOT directly identify the UAV
dynamics, impose aerodynamic feasibility, or introduce new flight state
inputs. The existing export contains EE commands, measured EE pose, gripper
width, image and contact force; complete base/actuator feedback is not in
that export. A later dynamics-supervised extension would need those signals.

## Implementation and controls

- Both complete pretrained backbones and projections frozen, two 16-token
  soft prompt banks, FP32 prompts, original Pi0.5 internal 32D / physical 8D.
- Stage I: image-free, action-only masked flow inpainting, hide 40 of 50
  valid action positions (or all available if the chunk is shorter).
  Clean visible actions provide bidirectional context; padded steps are
  excluded from SAP attention/loss. Only the action prompt is optimized.
- Stage II: 500 conditional bridge updates, both prompts, CPC active.
- Stage III: 7500 conditional flow updates, both prompts, CPC active.
  Stage I defaults to 2000 updates; total 10000.
- Original attention visibility retained for training AND cached inference.
  CPC bounds relative AdamW learning updates, excluding weight decay,
  as in original PrimingVLA; it is bypassed during SAP.
- At the Bridge -> Adaptation boundary (2500 updates), reset AdamW moments
  and restart LR, as in the original staged recipe. Direct uses exactly
  the same reset/restart boundary, LR schedule and clipping boundary.
  Set --transition carry_global for a matched no-reset/global-LR control.
  Both recipes inherit the local compliant baseline optimizer/LR values;
  this is not a byte-for-byte port of the LeRobot trainer. SAP and flow use
  separate loaders over the same episode/frame universe. Not exact GPU-hour
  matching.
- --variant direct: 10000 conditional updates, same prompt count and CPC.
  --variant full_mask: SAP with all valid actions noised.
  --variant shuffled: shuffle valid action positions before SAP; negative
  control for time structure. --no-cpc: turn off CPC.
  --no-force: original 8D input; default force-aware 10D.
- No change to current full-FT baselines, force_aware, main, OpenPI submodule,
  compliant physics, H50/H25 evaluation, success criteria or gripper control.
- Save only final prompt tensors + optimizer + normalization + manifest
  (requires original base weights at serving). No intermediate recovery.
  This is a new PEFT checkpoint format, not a full model.safetensors.

## A100 setup

Use the same local checkout with the previously installed compliant
baseline config and force-aware norm stats. Keep submodule local edits.

```bash
cd ~/ambench
git fetch origin
git switch -c priming --track origin/priming
cd ext/openpi
source .venv/bin/activate
export OPENPI_DATA_HOME=/data/models/openpi
export HF_HOME=/data/wyn/cache/huggingface
export HF_LEROBOT_HOME=/data/datasets/AMBench/lemon
export JAX_PLATFORMS=cpu
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
mkdir -p ~/ambench/logs
set -o pipefail
CUDA_VISIBLE_DEVICES="" python ../../scripts/priming/test_contracts.py
CUDA_VISIBLE_DEVICES="" python -u ../../scripts/priming/run.py check
```

The check compares the SAP reader with actual normalized OpenPI training
targets, including near episode ends. Do not train if it fails.

Before launching 10k, run a three-update smoke test on the available GPU(s).
It checks action-only and conditional gradient routing plus cached inference.

```bash
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node=2 \
  ../../scripts/priming/run.py smoke 2>&1 | tee ~/ambench/logs/priming_smoke.log
```

After it passes, run matched prompt-based experiments sequentially:
```bash
for VARIANT in direct priming; do
  CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node=2 \
    ../../scripts/priming/run.py train --variant "$VARIANT" \
    2>&1 | tee "$HOME/ambench/logs/priming-${VARIANT}-force-10k.log" || break
done
```

Output:
`/data1/wyn/chkpt/AMBench/priming/{direct,priming}-force-cpc-p16-16-seed0/10000/`.
To train the corresponding 8D models, add --no-force to each command.
Do not compare PEFT vs full-FT as if only priming changed; Direct Dual-Prompt
is the matched control for the effect of priming.

## Serve and evaluate

On a free GPU, with the same environment:
```bash
CUDA_VISIBLE_DEVICES=3 python -u ../../scripts/priming/run.py serve \
  --variant priming --port 8006
```

Forward A100 port 8006 to 4090 local port 18006. Verify the complete
checkpoint identity in the server metadata: variant, 10000 global steps,
force_aware, state_dim, and full checkpoint path. Use the existing
force-aware evaluator with --force-aware, same H25/20Hz/30 trials/seeds
2000--2029, strict success, compliant K5000 D10, and a separate output
directory. For --no-force checkpoints omit --force-aware. Evaluate direct
with --variant direct and its own port/directory. Never reuse baseline
combined directories.

### Resumable evaluation on the 4090

Keep the existing IsaacLab environment. Checkout the priming branch on the
4090 and activate the existing AM-Bench environment. With the two A100
services and SSH forwards ready (8006 -> 18006 for priming, 8007 -> 18007 for
direct), run:

```bash
cd ~/AMBench/ambench
source ~/AMBench/activate_ambench.sh
python -u scripts/priming/eval_resume.py --check-only
set -o pipefail
python -u scripts/priming/eval_resume.py 2>&1 | tee -a ~/AMBench/logs/eval_priming_resume.log
```

The script validates complete checkpoint identities, uses separate attempt
directories and resumes from the next unfinished seed. The evaluator checks
the checkpoint again on its actual WebSocket connection. Existing results
are not overwritten; missing summaries or non-network errors require manual
inspection. A real SSH outage must be repaired before restarting the script.
Use `--variants priming` or `--variants direct` to evaluate just one model,
or override the two local ports if needed. No model retraining is required.

## Verification status

The CPU tests and smoke test are supplied for execution in the existing
A100 OpenPI environment. The branch has not been GPU-trained by the
repository update. Use the checks as mandatory gates before full training.
