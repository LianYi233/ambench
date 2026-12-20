#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
# Invoked after wb_c.sh verifies the dedicated paired inference tunnel.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[[ $# == 2 && ( $1 == 5 || $1 == 30 ) && $2 == /* ]] || exit 2
count=$1
checkpoint=$2
scripts=scripts/flight_aware
output=$(mktemp -d "$PWD/results/wb-d${count}-XXXXXXXX")
printf 'RESULT_DIR=%s\n' "$output"
printf '%s\n' "$output" > "results/latest_wb_d${count}.txt"

# Sequential processes keep one Isaac instance on the GPU and separate the v2 logs and videos.
python -c 'from scipy.interpolate import PchipInterpolator'
files=()
for variant in D0 D1 D2; do
    printf '\n[WholeBody %s] %s rollouts, checkpoint %s\n' "$variant" "$count" "$checkpoint"
    bash "$scripts/reevaluate_energy.sh" "$count" "$checkpoint" --wholebody-d "$variant" "$output"
    for file in source_commit.txt launcher_exit_code.txt eval_summary.json energy_summary.json \
                energy_report.txt initialization.jsonl energy_trials.jsonl; do
        [[ -s "$output/$variant/$file" ]] || { echo "Missing $variant/$file" >&2; exit 1; }
        files+=("$variant/$file")
    done
done

python "$scripts/wb_d_report.py" "$output" | tee "$output/comparison.txt"
grep -Fxq "WB_D_OK=$((3 * count))" "$output/comparison.txt"
cd "$output"
tar -czf wb_d_results.tar.gz.tmp -- comparison.txt comparison.csv comparison.json "${files[@]}"
mv wb_d_results.tar.gz.tmp wb_d_results.tar.gz
printf 'RESULT_DIR=%s\nARCHIVE=%s/wb_d_results.tar.gz\n' "$output" "$output"
