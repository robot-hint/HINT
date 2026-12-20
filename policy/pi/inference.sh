#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
CONFIG="pi05_piper_spell_HINT"
CHECKPOINT_DIR="./checkpoints/${CONFIG}/hint_spell/5000"

python agent_policy/server_hint_piper.py \
    --config "${CONFIG}" --checkpoint-dir "${CHECKPOINT_DIR}" \
    --host 127.0.0.1 --port 8001
