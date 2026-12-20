#!/usr/bin/env bash
# Export LeRobot episodes with HINT steering. Pass --overwrite only for a deliberate rebuild.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

args=()
[[ -z ${SRC_ROOT:-} ]] || args+=(--src-root "$SRC_ROOT")
[[ -z ${DST_ROOT:-} ]] || args+=(--dst-root "$DST_ROOT")
[[ -z ${REASONING_AGENT_CONFIG:-} ]] || args+=(--config "$REASONING_AGENT_CONFIG")
[[ -z ${GPU_IDS:-} ]] || args+=(--gpu-ids "$GPU_IDS")
[[ -z ${NUM_WORKERS:-} ]] || args+=(--num-workers "$NUM_WORKERS")
if (( $# == 0 )) && [[ -z ${SRC_ROOT:-} || -z ${DST_ROOT:-} ]]; then
    set -- --help
fi
exec "${REASONING_AGENT_PYTHON:-python}" -m hint.dataset_export.preprocessing.prepare_dataset "${args[@]}" "$@"
