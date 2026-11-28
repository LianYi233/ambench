# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Optional FA-Hexa finger telemetry schema (independent of Isaac Sim)."""

import numpy as np

# L/R order follows FA-Hexa's ordered left/right finger joint names.
CONTACT_FEATURE_NAMES = {
    "gripper_contact_force_w": ("left_x_N", "left_y_N", "left_z_N", "right_x_N", "right_y_N", "right_z_N"),
    "gripper_contact_force_n": ("left_N", "right_N"),
    "gripper_net_force_w": ("left_x_N", "left_y_N", "left_z_N", "right_x_N", "right_y_N", "right_z_N"),
    "gripper_joint_pos": ("left_m", "right_m"),
    "gripper_joint_vel": ("left_m_per_s", "right_m_per_s"),
}


def contact_feature_array(key, value):
    """Validate and copy a single frame, so stored samples cannot alias live buffers."""
    result = np.array(value, dtype=np.float32, copy=True)
    expected = (len(CONTACT_FEATURE_NAMES[key]),)
    if result.shape != expected or not np.isfinite(result).all():
        raise ValueError(f"Invalid {key}: expected finite array of shape {expected}, got {result.shape}")
    return result


def present_contact_features(keys, prefix=""):
    """Require all telemetry channels or none; never silently drop a partial schema."""
    found = {key for key in CONTACT_FEATURE_NAMES if prefix + key in keys}
    if found and found != set(CONTACT_FEATURE_NAMES):
        raise ValueError(f"Incomplete gripper telemetry: missing {sorted(set(CONTACT_FEATURE_NAMES) - found)}")
    return found
