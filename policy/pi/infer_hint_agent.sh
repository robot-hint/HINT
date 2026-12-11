# Policy server for the split HINT deploy. The robot client talks to HINT
# itself and sends highlighted frames, attention, state and the instruction.
# CUDA_VISIBLE_DEVICES=1 python agent_policy/server_hint_piper.py \
#     --port 8001 \
#     --config pi05_piper_sort_mixed_HINT \
#     --checkpoint-dir /mnt/hzx/data/ckpt/finetuned/pi05_piper_classify_mixed_IntentAgent_both/49999

CUDA_VISIBLE_DEVICES=1 python agent_policy/server_hint_piper.py \
    --port 8001 \
    --config pi05_piper_sort_mixed_HINT \
    --checkpoint-dir /mnt/hzx/data/ckpt/finetuned/pi05_piper_classify_mixed_IntentAgent_both/49999
