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
2500. Both use explicit phase-specific sampler and RNG seeds (0, 100000,
200000) with a new conditional iterator at each boundary. This ensures
the same phase starts when restarting from a checkpoint; GPU kernels are
not guaranteed bitwise deterministic. The new two-GPU protocol disables
AdamW foreach to reduce peak optimizer memory. Same update counts and
same phase-specific data/noise seed. In the first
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
mismatch. The launcher pins physical GPU2,3 and uses a global batch of 8
(local batch 4), with a configurable 55 GiB free-memory preflight per GPU.
For example, set MIN_FREE_GIB=60 before the launcher to require more
headroom. This threshold is not a model-memory guarantee or reservation.
Use the per-rank [MEMORY] diagnostics to inspect cumulative peak PyTorch
allocated/reserved memory and instantaneous device-wide free memory.
The launcher exports the required environment variables inside the script
so tmux cannot lose them.

```bash
cd ~/ambench
bash scripts/priming_fullft/launch_gpu23.sh smoke
```

Smoke performs two actual optimizer steps per phase (six updates total)
and stock cached inference. No checkpoint is saved. Inspect both ranks'
peak allocated/reserved memory and remaining device memory; account for
non-PyTorch allocations and other jobs. If BOTH smoke tests pass with
reasonable headroom, in tmux run:

```bash
cd ~/ambench
bash scripts/priming_fullft/launch_gpu23.sh train
```

Run one variant with `bash scripts/priming_fullft/launch_gpu23.sh train priming`.
Both training and recovery require two ranks to match the new protocol.
Output: /data1/wyn/chkpt/AMBench/priming_fullft/{priming,matched}-force-fullft-10000-seed0/{2000,2500,10000}.

| Checkpoint | Contents | Recovery |
|---|---|---|
| 2000 | Full model, action-side AdamW state, metadata, norm stats | Continue Bridge, retain moments and step counters |
| 2500 | Full model, metadata, norm stats | Continue Adaptation, fresh AdamW and restarted LR |
| 10000 | Full model, metadata, norm stats | Final evaluation; optional --save-optimizer |

The trainer's default --resume auto selects the latest complete boundary
and skips a validated final checkpoint. Restart the same launcher after
an interruption. --resume 2000 or --resume 2500 explicitly selects an
existing latest boundary; --resume none refuses an existing run.
Each directory is published atomically only after all files are written.
A tmp_<step> directory from an interrupted write must be inspected and
archived before retrying; nothing is silently overwritten or deleted.
No checkpoint from the earlier failed four-GPU run was saved. Resume only
from the new two-rank protocol. Changes within a phase since its last
completed boundary are lost. A dedicated phase seed and loader restart are
used rather than trying to serialize a live multiprocess DataLoader.
GPU occupancy can change during training; startup checks are not a
reservation. If possible coordinate GPU access with other users.

## Serving and closed-loop evaluation

On the A100, check that training has stopped and both final checkpoints
exist. Start the services in separate tmux sessions:

```bash
cd ~/ambench
tmux new-session -d -s serve-fullft-priming "bash $HOME/ambench/scripts/priming_fullft/serve_gpu23.sh priming"
tmux new-session -d -s serve-fullft-matched "bash $HOME/ambench/scripts/priming_fullft/serve_gpu23.sh matched"
```

The scripts use GPU3:8008 (priming) and GPU2:8009 (matched), and load
the original full model.safetensors via stock OpenPI. They do not touch
GPU0/1. On the 4090 checkout priming_fullft, keep the existing environment,
and create SSH forwards (local 18008/18009 -> remote 8008/8009):

```bash
cd ~/AMBench/ambench
source ~/AMBench/activate_ambench.sh
ssh -fN -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 \
  -L 127.0.0.1:18008:127.0.0.1:8008 \
  -L 127.0.0.1:18009:127.0.0.1:8009 wyn@166.111.72.215
python -u scripts/priming_fullft/eval_resume.py --check-only
set -o pipefail
python -u scripts/priming_fullft/eval_resume.py 2>&1 | tee -a ~/AMBench/logs/eval_actionfirst_fullft.log
```

Same 30 episodes, seeds 2000-2029, H25, 20Hz, compliant K5000 D10,
strict success, GPU0 on 4090, EE and scene videos. The new launcher checks
actual checkpoint identity, method, parameter count, two-rank training
protocol, phase objectives, and zero prompt parameters. It resumes only
from finalized summaries and preserves each attempt, records failure
types, and writes combined and paired results. Only network interruptions
with finalized summaries are retried automatically. For an SSH outage,
repair the tunnel and restart the same command; inspect unfinalized runs
before moving them outside the scan pattern. Do not use the previous
prompt-only eval launcher. With --variants priming only one model is needed.

## Verification

The source is checked against the pinned OpenPI interfaces; the actual
full-FT GPU smoke tests and 10000-step training must be run on the A100.
