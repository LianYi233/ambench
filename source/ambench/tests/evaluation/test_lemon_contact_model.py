# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

import pytest

from ambench.lemon_contact_model import resolve_lemon_contact_model


def test_original_and_matched_rigid_modes():
    original = resolve_lemon_contact_model({})
    assert original.mode == "rigid"
    assert not original.override_material
    matched = resolve_lemon_contact_model({"AMBENCH_LEMON_CONTACT_MODEL": "matched_rigid"})
    assert matched.override_material
    assert (matched.stiffness, matched.damping) == (0.0, 0.0)


def test_compliant_defaults_and_overrides():
    cfg = resolve_lemon_contact_model({"AMBENCH_LEMON_CONTACT_MODEL": "compliant"})
    assert (cfg.stiffness, cfg.damping) == (2000.0, 10.0)
    cfg = resolve_lemon_contact_model({
        "AMBENCH_LEMON_CONTACT_MODEL": "compliant",
        "AMBENCH_LEMON_CONTACT_STIFFNESS": "1000",
        "AMBENCH_LEMON_CONTACT_DAMPING": "5",
    })
    assert (cfg.stiffness, cfg.damping) == (1000.0, 5.0)


@pytest.mark.parametrize("key,value", [
    ("AMBENCH_LEMON_CONTACT_MODEL", "soft"),
    ("AMBENCH_LEMON_CONTACT_STIFFNESS", "0"),
    ("AMBENCH_LEMON_CONTACT_STIFFNESS", "nan"),
    ("AMBENCH_LEMON_CONTACT_DAMPING", "-1"),
    ("AMBENCH_LEMON_CONTACT_DAMPING", "inf"),
])
def test_invalid_config(key, value):
    env = {"AMBENCH_LEMON_CONTACT_MODEL": "compliant", key: value}
    with pytest.raises(ValueError):
        resolve_lemon_contact_model(env)
