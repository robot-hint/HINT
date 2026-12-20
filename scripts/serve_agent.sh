#!/usr/bin/env bash
# Select the Slow and Fast agents, tracking and policy URL in the inference YAML.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${REASONING_AGENT_PYTHON:-python}" -m hint.serving "$@"
