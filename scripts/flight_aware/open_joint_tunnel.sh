#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

LOCAL_PORT=18005
SERVER_PORT=8005

if [[ "$#" -ne 1 || "$1" == -* ]]; then
    printf 'Usage: bash %s USER@A100_HOST_OR_SSH_ALIAS\n' "$0" >&2
    exit 2
fi
SSH_DESTINATION="$1"

# Run on the simulator machine after starting the model server on A100.
# Reuse the user's existing SSH keys/configuration; do not replace a live tunnel.
ssh -fN \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=6 \
    -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${SERVER_PORT}" \
    "$SSH_DESTINATION"
printf '[OK] SSH forwarding started: localhost:%s -> A100 localhost:%s\n' "$LOCAL_PORT" "$SERVER_PORT"
