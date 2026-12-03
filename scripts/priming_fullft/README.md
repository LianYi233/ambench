# Action-first Full-FT for force-aware aerial Pi0.5

This branch starts from force_aware, not the failed prompt-only branch.
It retains Action-first Learning, not prompt-based PEFT or CPC.
All original OpenPI model weights and inference code are preserved. No new
trainable tensors or inference modules. Initialize from the same original
pi05_base_pytorch, NOT the previously trained 50% checkpoint.

## Protocol

| Variant | First 2000 updates (action-side only) | Next 500 (all weights) | Final 7500 (all weights) |
|---|---|---|---|
| priming | Image-free masked flow inpainting (SAP) | Conditional flow | Conditional flow |
| matched | Original conditional flow | Conditional flow | Conditional flow |

Both use Compliant80, EE-only images, 10D state (including left/right force),
original 8D physical actions and 32D padded flow target, H50, 20Hz, seed 0,
global batch 8, BF16. Both inherit the successful force-aware baseline LR,
AdamW and gradient clipping. Both reset AdamW moments and restart LR at step
2500. Same update counts and same phase-II data/noise seed. In the first
phase, VLM weights do not change. SAP does not run the VLM; matched
conditional preparation computes and discards VLM gradients before AdamW
to keep DDP registration stable. No AdamW moment or decay update is applied
to frozen VLM weights. This control matches update scope and scheduling,
not GPU-hours or the masking pattern. A later full-mask control can isolate
the masking objective. Bridge introduces all original trainable weights;
the final stage is distinguished by the optimizer reset. Parameter counts
are printed from the actual instantiated model; unused original LM-head
tensors may not receive gradients under the flow loss.

The SAP reader uses the actual measured EE anchor, the original relative
action conversion, identical quantile statistics, 40 masked valid steps of
50, no RGB/language/force, and no terminal padding in its loss or attention.
The conditional loss is the unchanged upstream full 32D loss.

The code cannot claim to learn the complete coupled flight/manipulator
dynamics from these data alone. It tests action structure learning as a
training strategy for the existing aerial embodiment.

## A100

Keep the local ext/openpi changes and current virtual environment. Do NOT
force-reset the submodule.

```bash
cd ~/ambench
git fetch origin
git switch -c priming_fullft --track origin/priming_fullft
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
CUDA_VISIBLE_DEVICES="" python ../../scripts/priming_fullft/test_contracts.py
CUDA_VISIBLE_DEVICES="" python -u ../../scripts/priming_fullft/run.py check
```

Check verifies actual local 50% baseline metadata and stats, and compares
normalized SAP actions with the original training loader. Do not bypass a
mismatch. Run the following ONLY after confirming 4 GPUs are free; change
the visible devices and nproc_per_node together (global batch remains 8).

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
for VARIANT in priming matched; do
  torchrun --standalone --nproc_per_node=4 ../../scripts/priming_fullft/run.py smoke --variant "$VARIANT" \
    2>&1 | tee "$HOME/ambench/logs/fullft-${VARIANT}-smoke.log" || break
done
```

Smoke performs one actual optimizer step per phase and stock cached inference.
No checkpoint is saved. If BOTH smoke tests pass, in tmux run:

```bash
set -eo pipefail
for VARIANT in priming matched; do
  torchrun --standalone --nproc_per_node=4 ../../scripts/priming_fullft/run.py train --variant "$VARIANT" \
    2>&1 | tee "$HOME/ambench/logs/fullft-${VARIANT}-force-10k.log"
done
```

Output: /data1/wyn/chkpt/AMBench/priming_fullft/{priming,matched}-force-fullft-10000-seed0/10000.
Only final full model.safetensors, metadata.pt, action_first.json and assets
are saved. Optional --save-optimizer includes the large final optimizer.pt.
There is no mid-run resume checkpoint; no previous baseline is overwritten.

## Serving

```bash
CUDA_VISIBLE_DEVICES=3 python -u ../../scripts/priming_fullft/run.py serve --variant priming --port 8008
CUDA_VISIBLE_DEVICES=2 python -u ../../scripts/priming_fullft/run.py serve --variant matched --port 8009
```

Run in separate terminals or tmux sessions. Stock OpenPI inference loads
the original full checkpoint, no prompts. For testing use the prior
force-aware evaluator with 30 episodes, seeds 2000-2029, H25, 20Hz,
compliant K5000 D10, same strict success, GPU0 on 4090. Use distinct output
directories and verify the full checkpoint path and method in server
metadata. The previous prompt-only evaluation launcher expects different
metadata and MUST NOT be used unchanged.

## Verification

The source is checked against the pinned OpenPI interfaces; the actual
full-FT GPU smoke tests and 10000-step training must be run on the A100.
