# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from ambench.gripper_contacts import CONTACT_FEATURE_NAMES, contact_feature_array, present_contact_features


def test_contact_schema_optional_but_complete():
    assert not present_contact_features(["observation.state", "action"], "observation.")
    keys = {"observation." + key for key in CONTACT_FEATURE_NAMES}
    assert present_contact_features(keys, "observation.") == set(CONTACT_FEATURE_NAMES)
    with pytest.raises(ValueError, match="Incomplete"):
        present_contact_features({"observation.gripper_contact_force_n"}, "observation.")


def test_contact_values_are_finite_and_snapshotted():
    original = np.array([1.0, 2.0], dtype=np.float32)
    snapshot = contact_feature_array("gripper_contact_force_n", original)
    original[:] = 0
    assert snapshot.tolist() == [1.0, 2.0]
    with pytest.raises(ValueError):
        contact_feature_array("gripper_contact_force_n", [1.0, np.nan])
    with pytest.raises(ValueError):
        contact_feature_array("gripper_contact_force_n", [1.0])
