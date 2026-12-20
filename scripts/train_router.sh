#!/usr/bin/env bash
# The router reads configs/agent/fast/router/train.yaml unless --config is set.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${REASONING_AGENT_PYTHON:-python}" -m hint.agents.fast.router.train "$@"
