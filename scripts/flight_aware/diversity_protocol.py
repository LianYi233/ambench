#!/usr/bin/env python3
# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Create a paired supplemental plan or audit a finalized collection session."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ambench.diversity_protocol import audit_collection, prepare_plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan_parser = subparsers.add_parser("plan", help="Write a new fixed plan without starting Isaac.")
    plan_parser.add_argument("--suite", choices=("pilot", "main"), default="pilot")
    plan_parser.add_argument("--output", type=Path, required=True)
    audit_parser = subparsers.add_parser("audit", help="Inspect attempt and expert-feedback logs.")
    audit_parser.add_argument("--session-root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        plan = prepare_plan(args.suite)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        print(f"PLAN={args.output.resolve()}")
        print(f"Scheduled {plan['expected_trials']} attempts; no simulation has run.")
        return 0
    root = args.session_root.resolve()
    plan = json.loads((root / "diversity_plan.json").read_text(encoding="utf-8"))
    trials = _read_jsonl(root / "diversity_trials.jsonl")
    feedback = _read_jsonl(root / "feedback_steps.jsonl")
    report = audit_collection(plan, trials, feedback)
    missing_videos = []
    for row in trials:
        if row.get("success") is not True:
            continue
        value = row.get("video_path")
        path = (root / value).resolve() if isinstance(value, str) and value else None
        if path is None or not path.is_relative_to(root) or not path.is_file() or path.stat().st_size == 0:
            missing_videos.append(row.get("trial_id"))
    report["video_files_checked"] = True
    report["missing_or_empty_videos"] = missing_videos
    if missing_videos:
        report["usable_for_training"] = False
        report["errors"].append("Successful trial preview files are missing, empty, or outside this session.")
    output = root / "diversity_protocol_audit.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "collection_complete",
                    "usable_for_training",
                    "diversity_evidence",
                    "successful_trials",
                    "scheduled_trials",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"DIVERSITY_PROTOCOL_AUDIT={output}")
    return 0 if report["usable_for_training"] and report["diversity_evidence"] == "observed" else 1


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
