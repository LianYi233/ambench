# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Small grouped predictors for descriptive demonstration-dataset diagnostics.

These are CPU ridge regressions, not policy training. Phase alignment uses
recorded future command events, and the predictors omit images. Their errors
describe predictability inside this collection; they do not measure causal
state use, closed-loop performance, or the benefit to a trained pi0.5 model.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

import numpy as np

MODEL_NAMES = ("phase_only", "phase_ee", "phase_ee_base_pose", "phase_ee_flight")
ALPHA_CANDIDATES = (0.1, 1.0, 10.0)
PHASE_KNOTS = 8


def run_predictability_probe(
    prepared: dict,
    groups: Sequence | None = None,
    seed: int = 0,
    folds: int = 5,
) -> dict:
    """Compare phase, pose and flight-velocity predictors on held-out episodes.

    Args:
        prepared: ``ids`` and ``aligned`` from ``prepare_episodes``. Every
            episode must have the same number of samples in each of three
            command-defined phases. Poses use wxyz quaternions and world axes.
        groups: Optional near-copy group labels in episode order. Every group
            stays intact in both the outer and inner cross-validation splits.
        seed: Seed for reproducible, size-balanced group assignment.
        folds: Requested outer folds, at least three; capped by group count.

    Returns:
        JSON-native report with grouped held-out errors in physical units,
        model definitions, fold membership and descriptive error changes.
        Fewer than three groups produces an explicit skipped report. All
        preprocessing and regularization selection use training folds only.

    The positional target is the recorded target position expressed relative
    to the current measured EE frame. The rotation target is the supplied
    relative rotation vector; its reported error is a Euclidean rotvec error,
    not a geodesic orientation error. Command/link frame conventions therefore
    remain relevant. These features are not an exact pi0.5 input transform.
    """
    if not isinstance(folds, (int, np.integer)) or isinstance(folds, bool) or folds < 3:
        raise ValueError("The requested outer fold count must be an integer of at least three.")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    raw_ids = prepared.get("ids", [])
    if not raw_ids or any(not isinstance(value, (int, np.integer)) for value in raw_ids):
        raise ValueError("prepared.ids must contain integer episode identifiers.")
    ids = [int(value) for value in raw_ids]
    if len(set(ids)) != len(ids) or len(prepared.get("aligned", [])) != len(ids):
        raise ValueError("Episode identifiers must be unique and match the aligned episode count.")
    group_codes = _group_codes(groups, len(ids))
    group_count = len(np.unique(group_codes))
    definitions = {
        "target_position": "Recorded EE target minus measured EE position, expressed in the measured EE frame.",
        "target_rotation": "Supplied recorded-target relative rotation vector; command/link frame convention applies.",
        "position_rmse_mm": "Root mean squared 3D position-error norm, in millimetres.",
        "rotation_vector_rmse_deg": "Root mean squared Euclidean rotation-vector-error norm, converted to degrees; not geodesic error.",
        "gripper_mae": "Mean absolute error of the continuous recorded gripper command, whose range is [-1, 1].",
        "phase_only": "Eight triangular basis functions in each of the three command-defined phases.",
        "phase_ee": "Phase basis plus current measured world EE position, orientation matrix and gripper width.",
        "phase_ee_base_pose": "Phase and EE features plus measured world base position and orientation matrix.",
        "phase_ee_flight": "The preceding features plus recorded world linear and angular base velocities.",
        "constant_reference": "The mean target of each outer training fold, without using test targets.",
        "weighting": "Equal episodes and equal aligned samples per phase; not time-weighted raw-frame error.",
        "phase_information": "Privileged offline alignment uses later command crossings and episode end time; it is not a deployable observation.",
        "preprocessing": "Feature and target centering/scaling are refitted using only the current training fold.",
        "limitations": (
            "Predictability within this collection is not causal state usefulness or closed-loop generalization. "
            "Images are omitted and the world-pose features differ from the pi0.5 state transform. "
            "A small error can reflect nearly constant targets; compare the constant reference. "
            "A linear probe can miss nonlinear information. Rotation-vector coordinates can be discontinuous near pi."
        ),
    }
    report = {
        "status": "skipped" if group_count < 3 else "ok",
        "episodes": len(ids),
        "group_count": group_count,
        "grouping": "individual_episodes" if groups is None else "provided_near_copy_groups",
        "seed": int(seed),
        "definitions": definitions,
    }
    if group_count < 3:
        report["reason"] = (
            "At least three distinct groups are needed for held-out evaluation and training-only "
            "regularization selection. No predictor comparison was run."
        )
        return report

    features, targets, phase_ids = _prepare_arrays(prepared["aligned"])
    fold_count = min(int(folds), group_count)
    assignments = _assign_grouped_folds(group_codes, fold_count, int(seed))
    predictions = {name: np.full_like(targets, np.nan) for name in MODEL_NAMES}
    constant_predictions = np.full_like(targets, np.nan)
    fold_reports = []

    # An optional BLAS limiter avoids launching many threads for tiny solves.
    # No new dependency is required, and the context restores prior settings.
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        thread_context = nullcontext()
    else:
        thread_context = threadpool_limits(limits=1, user_api="blas")
    with thread_context:
        for outer_fold in range(fold_count):
            train = np.flatnonzero(assignments != outer_fold)
            test = np.flatnonzero(assignments == outer_fold)
            train_groups = group_codes[train]
            inner_count = min(3, len(np.unique(train_groups)))
            inner_assignments = _assign_grouped_folds(train_groups, inner_count, int(seed) + 1000 + outer_fold)
            train_targets = targets[train].reshape(-1, targets.shape[-1])
            constant_predictions[test] = train_targets.mean(axis=0)
            fold_report = {
                "outer_fold": outer_fold,
                "train_episode_ids": [ids[index] for index in train],
                "test_episode_ids": [ids[index] for index in test],
                "train_group_indices": np.unique(group_codes[train]).tolist(),
                "test_group_indices": np.unique(group_codes[test]).tolist(),
                "inner_validation_group_indices": [
                    np.unique(train_groups[inner_assignments == index]).tolist() for index in range(inner_count)
                ],
                "selected_alpha": {},
            }
            for name in MODEL_NAMES:
                values = features[name]
                losses = np.zeros(len(ALPHA_CANDIDATES))
                for inner_fold in range(inner_count):
                    inner_train = train[inner_assignments != inner_fold]
                    inner_test = train[inner_assignments == inner_fold]
                    fit_x = values[inner_train].reshape(-1, values.shape[-1])
                    fit_y = targets[inner_train].reshape(-1, targets.shape[-1])
                    validation_x = values[inner_test].reshape(-1, values.shape[-1])
                    validation_y = targets[inner_test].reshape(-1, targets.shape[-1])
                    for alpha_index, alpha in enumerate(ALPHA_CANDIDATES):
                        prediction, train_scale = _ridge_predict(fit_x, fit_y, validation_x, alpha)
                        # Episodes have equal aligned sample counts, so this
                        # weight also gives every validation episode equal weight.
                        losses[alpha_index] += np.mean(((prediction - validation_y) / train_scale) ** 2) * len(
                            inner_test
                        )
                selected_alpha = ALPHA_CANDIDATES[int(np.argmin(losses))]
                prediction, _ = _ridge_predict(
                    values[train].reshape(-1, values.shape[-1]),
                    train_targets,
                    values[test].reshape(-1, values.shape[-1]),
                    selected_alpha,
                )
                predictions[name][test] = prediction.reshape(len(test), targets.shape[1], targets.shape[-1])
                fold_report["selected_alpha"][name] = selected_alpha
            fold_reports.append(fold_report)

    if any(not np.isfinite(value).all() for value in [constant_predictions, *predictions.values()]):
        raise RuntimeError("The grouped probe did not produce finite predictions for every held-out episode.")
    models = {name: _errors(prediction, targets) for name, prediction in predictions.items()}
    constant_errors = _errors(constant_predictions, targets)
    report.update(
        {
            "outer_folds": fold_count,
            "inner_folds_max": 3,
            "alpha_candidates": list(ALPHA_CANDIDATES),
            "phase_basis_knots": PHASE_KNOTS,
            "samples_per_episode": int(targets.shape[1]),
            "feature_dimensions": {name: int(value.shape[-1]) for name, value in features.items()},
            "models": models,
            "constant_reference": constant_errors,
            "phase_increment": _error_change(constant_errors, models["phase_only"]),
            "base_pose_increment": _error_change(models["phase_ee"], models["phase_ee_base_pose"]),
            "velocity_increment": _error_change(models["phase_ee_base_pose"], models["phase_ee_flight"]),
            "fold_assignments": [
                {"episode_id": episode, "group_index": int(group_codes[index]), "outer_fold": int(assignments[index])}
                for index, episode in enumerate(ids)
            ],
            "folds": fold_reports,
            "episode_metrics": [
                {
                    "episode_id": episode,
                    "group_index": int(group_codes[index]),
                    "outer_fold": int(assignments[index]),
                    "constant_reference": _errors(constant_predictions[index], targets[index]),
                    "models": {name: _errors(value[index], targets[index]) for name, value in predictions.items()},
                }
                for index, episode in enumerate(ids)
            ],
            "phase_metrics": [
                {
                    "phase_id": phase,
                    "constant_reference": _errors(
                        constant_predictions[phase_ids == phase], targets[phase_ids == phase]
                    ),
                    "models": {
                        name: _errors(value[phase_ids == phase], targets[phase_ids == phase])
                        for name, value in predictions.items()
                    },
                }
                for phase in range(3)
            ],
        }
    )
    return report


def _group_codes(groups: Sequence | None, count: int) -> np.ndarray:
    labels = list(range(count)) if groups is None else list(groups)
    if len(labels) != count:
        raise ValueError("groups must contain one label per episode.")
    codes, lookup = [], {}
    for value in labels:
        if value is None or isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise ValueError("Group labels must not be missing or nonfinite.")
        try:
            code = lookup.setdefault(value, len(lookup))
        except TypeError as error:
            raise ValueError("Group labels must be hashable scalar identifiers.") from error
        codes.append(code)
    return np.asarray(codes, dtype=int)


def _prepare_arrays(aligned: list[dict]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    features = {name: [] for name in MODEL_NAMES}
    targets, phases = [], []
    phase_counts = None
    expected_widths = {
        "ee_pos": 3,
        "ee_quat": 4,
        "base_pos": 3,
        "base_quat": 4,
        "base_lin_vel": 3,
        "base_ang_vel": 3,
        "relative_action_xyz": 3,
        "relative_action_rotvec": 3,
        "action": 8,
    }
    for episode in aligned:
        raw_phase = np.asarray(episode.get("phase_id"), dtype=float)
        local_phase = np.asarray(episode.get("phase_u"), dtype=float)
        if (
            raw_phase.ndim != 1
            or local_phase.shape != raw_phase.shape
            or not np.isfinite(raw_phase).all()
            or not np.isfinite(local_phase).all()
            or not np.isin(raw_phase, [0, 1, 2]).all()
            or np.any(np.diff(raw_phase) < 0)
            or np.any((local_phase < 0) | (local_phase > 1))
        ):
            raise ValueError(
                "Aligned phase_id/phase_u must describe three ordered phases with local fractions in [0, 1]."
            )
        phase_id = raw_phase.astype(int)
        counts = np.bincount(phase_id, minlength=3)
        if np.any(counts == 0) or len(set(counts.tolist())) != 1:
            raise ValueError("Every episode must have the same positive sample count in each of its three phases.")
        if phase_counts is not None and not np.array_equal(counts, phase_counts):
            raise ValueError("Aligned episodes must use identical phase sample counts.")
        phase_counts = counts
        length = len(phase_id)
        arrays = {}
        for name, width in expected_widths.items():
            value = np.asarray(episode.get(name), dtype=float)
            if value.shape != (length, width) or not np.isfinite(value).all():
                raise ValueError(f"{name} must have finite shape ({length}, {width}).")
            arrays[name] = value
        width = np.asarray(episode.get("gripper_width"), dtype=float).reshape(-1)
        if width.shape != (length,) or not np.isfinite(width).all():
            raise ValueError("gripper_width must provide one finite value per aligned sample.")
        hats = np.maximum(0.0, 1.0 - np.abs(local_phase[:, None] - np.linspace(0, 1, PHASE_KNOTS)) * (PHASE_KNOTS - 1))
        phase_basis = np.concatenate([hats * (phase_id == phase)[:, None] for phase in range(3)], axis=1)
        ee = np.column_stack((arrays["ee_pos"], _rotation_features(arrays["ee_quat"]), width))
        base_pose = np.column_stack((arrays["base_pos"], _rotation_features(arrays["base_quat"])))
        flight = np.column_stack((arrays["base_lin_vel"], arrays["base_ang_vel"]))
        features["phase_only"].append(phase_basis)
        features["phase_ee"].append(np.column_stack((phase_basis, ee)))
        features["phase_ee_base_pose"].append(np.column_stack((phase_basis, ee, base_pose)))
        features["phase_ee_flight"].append(np.column_stack((phase_basis, ee, base_pose, flight)))
        targets.append(
            np.column_stack((arrays["relative_action_xyz"], arrays["relative_action_rotvec"], arrays["action"][:, -1]))
        )
        phases.append(phase_id)
    return {name: np.stack(value) for name, value in features.items()}, np.stack(targets), np.stack(phases)


def _rotation_features(quaternion: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quaternion, axis=1)
    if np.any(norm < 1e-12):
        raise ValueError("Orientation features require nonzero measured quaternions.")
    w, x, y, z = (quaternion / norm[:, None]).T
    return np.column_stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        )
    )


def _assign_grouped_folds(groups: np.ndarray, folds: int, seed: int) -> np.ndarray:
    unique, sizes = np.unique(groups, return_counts=True)
    if folds < 2 or folds > len(unique):
        raise ValueError("Each grouped split needs at least two nonempty folds.")
    rng = np.random.default_rng(seed)
    order = sorted(rng.permutation(len(unique)), key=lambda index: -sizes[index])
    loads = np.zeros(folds, dtype=int)
    assignment = np.full(len(groups), -1, dtype=int)
    for index in order:
        fold = int(rng.choice(np.flatnonzero(loads == loads.min())))
        assignment[groups == unique[index]] = fold
        loads[fold] += sizes[index]
    return assignment


def _ridge_predict(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    x_mean, x_std = train_x.mean(axis=0), train_x.std(axis=0)
    y_mean, y_std = train_y.mean(axis=0), train_y.std(axis=0)
    x_scale = np.where(x_std < 1e-8, 1.0, x_std)
    y_scale = np.where(y_std < 1e-8, 1.0, y_std)
    design = (train_x - x_mean) / x_scale
    normalized_y = (train_y - y_mean) / y_scale
    gram = design.T @ design
    gram.flat[:: gram.shape[0] + 1] += alpha
    coefficient = np.linalg.solve(gram, design.T @ normalized_y)
    prediction = ((test_x - x_mean) / x_scale) @ coefficient
    return prediction * y_scale + y_mean, y_scale


def _errors(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    residual = (prediction - target).reshape(-1, 7)
    return {
        "position_rmse_mm": float(1000 * np.sqrt(np.mean(np.sum(residual[:, :3] ** 2, axis=1)))),
        "rotation_vector_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(np.sum(residual[:, 3:6] ** 2, axis=1))))),
        "gripper_mae": float(np.mean(np.abs(residual[:, 6]))),
    }


def _error_change(reference: dict, extended: dict) -> dict:
    result = {
        "interpretation": "Positive means lower held-out predictor error, not a causal or policy-performance gain."
    }
    for name in ("position_rmse_mm", "rotation_vector_rmse_deg", "gripper_mae"):
        difference = reference[name] - extended[name]
        result[name + "_reduction"] = difference
        result[name + "_reduction_percent"] = 100.0 * difference / reference[name] if reference[name] > 1e-10 else None
    return result
