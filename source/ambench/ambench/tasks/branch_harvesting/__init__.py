# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Independent single-episode branch-harvesting prototype registration."""
import gymnasium as gym

gym.register(
    id="BranchHarvesting-Am-FAHexa-Abs-PID-Direct-v0",
    entry_point=f"{__name__}.branch_harvesting_env:BranchHarvesting",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point":f"{__name__}.branch_harvesting_env_cfg:BranchHarvestingEnvCfg"},
)
# Deliberately no scripted_policy_entry_point yet: branch smoke has its own
# checked reference planner; do not route the wall expert into this task.
