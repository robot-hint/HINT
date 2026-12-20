export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
CONFIG="pi05_piper_spell_HINT"
EXP_NAME="hint_spell"

# Set COMPUTE_NORM_STATS=0 to reuse statistics for the same dataset.
if [[ "${COMPUTE_NORM_STATS:-1}" == 1 ]]; then
    python scripts/compute_norm_stats.py --config-name "${CONFIG}"
fi

python scripts/train.py "${CONFIG}" --exp-name "${EXP_NAME}"
