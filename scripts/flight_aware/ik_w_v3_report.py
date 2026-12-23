# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Validate resumable W trials and report controlled deliveries for paired seeds."""

from __future__ import annotations

import io
import math
from collections import Counter
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from controlled_delivery import PROTOCOL
from ik_w import RULES, validate_server
from ik_w_report import FIELDS, _allocation_fields
from prepare_joint_data import read_json, read_jsonl, require
from summarize_energy_eval import summarize
from wb_d_report import _check_protocol, _trial, audit_groups, publish, summarize_groups

STATUS = {
    "no_pickup": "无抓取",
    "no_sustained_hold": "未持续抓稳",
    "carrying": "仍在抓持",
    "early_slip": "提前滑落",
    "accidental_in_bin": "滑落入盒",
    "release_unverified": "松爪未验证",
    "delivery_unconfirmed": "投放未确认",
    "controlled_delivery": "受控投放",
}


def _settings(meta: dict, variant: str, *, seed: int, checkpoint: str) -> None:
    require(meta["Seed"] == seed and meta["Requested rollouts"] == 1, "Expected one rollout with the requested seed")
    settings = meta["IK W"]
    require(settings["variant"] == variant and settings["rule"] == RULES[variant], "Wrong IK rule")
    require(
        meta["Flight-aware"] is True and meta["Force-aware"] is False and meta["Whole-body"] is False,
        "Expected EE-Flight evaluation",
    )
    validate_server(meta["Server metadata"], checkpoint)
    protocol = meta["Evaluation protocol"]
    require(
        protocol.get("success") == PROTOCOL["name"] and protocol.get("controlled_delivery") == PROTOCOL,
        "Missing or changed controlled-delivery protocol",
    )


def _energy(path: Path, row: dict) -> None:
    records = read_jsonl(path / "energy_trials.jsonl")
    require(len(records) == 1, f"Expected a single energy trial in {path}")
    trial = records[0]
    shared = ("completed", "success", "termination_reason", "executed_steps", "battery")
    require(
        trial["trial_id"] == row["rollout_idx"] == 0
        and trial["env_index"] == 0
        and trial["energy_score"] == row["battery"]["energy_score"]
        and all(trial[k] == row[k] for k in shared),
        f"Energy trial disagrees with rollout in {path}",
    )


def _fields(row: dict) -> dict:
    """Check the event sequence and retain the old stopping time separately from v3 outcomes."""
    d, terminal = row["controlled_delivery"], row["terminal_task_diagnostics"]
    status, controlled = d["status"], d["controlled"]
    depleted = terminal["battery_depleted"]
    require(status in STATUS and controlled is (status == "controlled_delivery"), "Inconsistent delivery status")
    require(
        terminal["controlled_delivery_confirmed"] is controlled
        and row["success"] is (controlled and not depleted)
        and terminal["task_success"] is row["success"]
        and row["battery"]["depleted"] is depleted,
        "Controlled delivery, budget and outcome disagree",
    )
    # Use sample times, not a rounded duration or a floating-point battery accumulator.
    end = row["executed_steps"] / PROTOCOL["hz"]
    keys = ("first_pickup_s", "first_hold_s", "first_v2_s", "release_s", "confirmed_s")
    pickup, hold, v2, release, confirmed = (d[k] for k in keys)
    for t in (pickup, hold, v2, release, confirmed):
        require(t is None or (type(t) in (int, float) and 0 < t <= end + 1e-5), "Invalid delivery event time")
    logged = row["ik_w"]["first_pickup_s"]
    require((pickup is None) == (logged is None) == (status == "no_pickup"), "Pickup mismatch")
    if pickup is not None:
        require(math.isclose(pickup, logged, abs_tol=1e-5), "Pickup timestamp mismatch")
    require(v2 is None or (pickup is not None and pickup <= v2), "v2 confirmation without a pickup")
    require(not terminal["delivery_confirmed"] or v2 is not None, "Missing first v2 confirmation")
    require(hold is None or (pickup is not None and hold - pickup >= PROTOCOL["hold_s"] - 1e-5), "Invalid hold")
    attempts, releases, event = d["attempts"], d["release_count"], d["last_release"]
    require(
        type(attempts) is int
        and type(releases) is int
        and 0 <= releases <= attempts
        and (attempts > 0) == (hold is not None)
        and (releases > 0) == (release is not None) == (event is not None),
        "Inconsistent hold or release counts",
    )
    if event is not None:
        require(hold <= release == event["time_s"], "Invalid release order")
    require(controlled is (confirmed is not None), "Confirmation mismatch")
    if controlled:
        require(
            terminal["delivery_confirmed"] is True
            and v2 is not None
            and v2 <= confirmed
            and math.isclose(confirmed, end, abs_tol=1e-5)
            and event is not None
            and event["in_zone"] is True
            and event["opening_confirmed"] is True
            and PROTOCOL["min_command_rise"] <= event["command_rise"] <= 2
            and math.isfinite(event["width_rise_m"])
            and event["width_rise_m"] >= PROTOCOL["min_width_rise_m"]
            and PROTOCOL["confirm_s"] - 1e-5 <= confirmed - release <= PROTOCOL["max_release_to_confirmation_s"] + 1e-5,
            "Invalid controlled release or confirmation",
        )
    # Under v2 a depletion tie is a failure. If v2 would have stopped earlier, v3's
    # additional execution time and energy cannot be attributed to that v2 run.
    earlier = v2 is not None and v2 < end - 0.5 / PROTOCOL["hz"]
    v2_success = v2 is not None and (earlier or not depleted)
    return dict(
        delivery_status=status,
        delivery_reason=d["reason"],
        first_hold_s=hold,
        release_s=release,
        confirmed_s=confirmed,
        controlled=controlled,
        hold_attempts=attempts,
        release_count=releases,
        release_in_zone=event["in_zone"] if event else None,
        command_rise=event["command_rise"] if event else None,
        width_rise_mm=1000 * event["width_rise_m"] if event else None,
        first_rejection=(d["first_rejection"] or {}).get("reason"),
        first_v2_s=v2,
        v2_success=v2_success,
        v2_earlier_stop=earlier,
        v2_only=v2_success and not row["success"],
        **_allocation_fields(row),
    )


def validate_trial(path: Path, variant: str, seed: int, checkpoint: str, commit: str) -> None:
    """Validate an individual trial before accepting it, regardless of staging directory name."""
    message, ok = summarize(path)
    require(ok, message)
    data = read_json(path / "eval_summary.json")
    meta = data["metadata"]
    _check_protocol(meta)
    _settings(meta, variant, seed=seed, checkpoint=checkpoint)
    require(commit and (path / "source_commit.txt").read_text().strip() == commit, "Wrong source revision")
    (row,) = data["rollouts"]
    _energy(path, row)
    _trial(row, row["ik_w"], row["ik_w"], variant, seed)
    _fields(row)


def audit_seed(directory: Path, seed: int, checkpoint: str, commit: str) -> tuple[dict, dict[str, list[dict]]]:
    """Verify matching W0–W4 layouts, starts, noise keys and v3 settings for one admitted seed."""
    settings = partial(_settings, seed=seed, checkpoint=checkpoint)

    def fields(row: dict) -> dict:
        _energy(directory / row["ik_w"]["variant"], row)
        return _fields(row)

    shared, groups = audit_groups(directory, RULES, "ik_w", settings, fields)
    require(shared["commit"] == commit, "Wrong source revision")
    return shared, groups


def _results(groups: dict[str, list[dict]]) -> dict:
    results = summarize_groups(groups)
    for variant, trials in groups.items():
        counts = Counter(t["delivery_status"] for t in trials)
        results[variant].update(
            rule=RULES[variant],
            allocation={key: fmean(t[key] for t in trials) for key in FIELDS},
            mean_r_span=fmean(t["max_r"] - t["min_r"] for t in trials),
            delivery_status_counts={key: counts[key] for key in STATUS},
            v2_confirmations=sum(t["first_v2_s"] is not None for t in trials),
            v2_successes=sum(t["v2_success"] for t in trials),
            v2_only_seeds=[t["seed"] for t in trials if t["v2_only"]],
            v2_earlier_stop_seeds=[t["seed"] for t in trials if t["v2_earlier_stop"]],
            controlled_depletion_ties=sum(t["controlled"] and not t["success"] for t in trials),
        )
    return results


def _print_delivery(results: dict) -> None:
    print("组别 | v2 成功 | 仅 v2 成功 | v2 会更早结束 | v3 成功 | 确认与耗尽同帧")
    for v, r in results.items():
        print(
            f"{v} | {r['v2_successes']} | {len(r['v2_only_seeds'])} | {len(r['v2_earlier_stop_seeds'])} | "
            f"{r['successes']} | {r['controlled_depletion_ties']}"
        )
    print("v2 按本轮轨迹首次满足旧判据统计。更早终止的回合在 v2 下看不到后续动作。能耗只按 v3 终止时刻计算。")
    print("组别 | " + " | ".join(STATUS.values()))
    for v, r in results.items():
        print(v + " | " + " | ".join(str(r["delivery_status_counts"][k]) for k in STATUS))
    print("每回合按终止时的投放状态计一次。受控投放与耗尽同帧时，记为失败。")
    print("组别 | 仅 v2 成功的种子 | 对 W0 新增成功的种子 | 对 W0 失去成功的种子")
    for v, r in results.items():
        print(f"{v} | {r['v2_only_seeds']} | {r['wins_vs_W0']} | {r['losses_vs_W0']}")


def report(root: Path, seeds: list[int], checkpoint: str, commit: str) -> None:
    """Audit all five rules per seed before publishing one paired comparison across seeds."""
    require(seeds and len(set(seeds)) == len(seeds), "Expected unique seeds")
    reference = None
    groups = {v: [] for v in RULES}
    for index, seed in enumerate(seeds):
        shared, paired = audit_seed(root / f"seed-{seed}", seed, checkpoint, commit)
        del shared["Seed"]
        if reference is None:
            reference = shared
        require(shared == reference, "Code, server or settings differ across seeds")
        for variant, (trial,) in paired.items():
            # The simulator starts each process at rollout index zero.
            trial["source_rollout_idx"] = trial["rollout_idx"]
            trial["rollout_idx"] = index
            groups[variant].append(trial)

    results = _results(groups)
    text = io.StringIO()
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        with redirect_stdout(text):
            publish(staging, {**reference, "Seeds": seeds}, groups, results)
            _print_delivery(results)
        (staging / "comparison.txt").write_text(text.getvalue(), encoding="utf-8")
        for extension in ("csv", "json", "txt"):
            name = f"comparison.{extension}"
            (staging / name).replace(root / name)
    print(text.getvalue(), end="")
    print(f"IK_W_V3_OK={len(seeds) * len(RULES)}")
