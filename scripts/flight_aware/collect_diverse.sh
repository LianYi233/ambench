#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

# Use the existing Isaac Lab / AM-Bench environment. GPU 1 is not used.
set -euo pipefail
GPU_ID=0
DIVERSITY_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DIVERSITY_REPO_ROOT="$(cd -- "$DIVERSITY_SCRIPT_DIR/../.." && pwd)"
cd "$DIVERSITY_REPO_ROOT"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export JAX_PLATFORMS=cpu
export AMBENCH_GRIPPER_CONTACTS=1
export AMBENCH_LEMON_CONTACT_MODEL=compliant
export AMBENCH_LEMON_CONTACT_STIFFNESS=2000
export AMBENCH_LEMON_CONTACT_DAMPING=10
export AMBENCH_STRICT_SUCCESS=1
export AMBENCH_STABLE_GRASP_S=0.3

python scripts/flight_aware/run_diverse_collection.py "$@"
