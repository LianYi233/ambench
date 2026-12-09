#!/usr/bin/env bash
# Public CBAG launcher; retain agent_launch.sh as the compatibility entry point.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/agent_launch.sh" "$@"
