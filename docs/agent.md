# Slow and Fast agents

[Slow](#slow-agent) chooses the next subtask and locates its target. [Fast](#fast-agent) selects the camera, tracks the target and decides when the action is complete.

For a new pick-and-place task, start with [Qwen and Fast VLM](../configs/inference/local/classify_slow_qwen_fast_vlm_local.yaml). To reproduce the main experiments, use [Qwen and a trained router](../configs/inference/local/classify_slow_qwen_fast_router_local.yaml).

## Shared agent settings

[Define the task](task_configuration.md) once and use the same `task.name` in the [data](data.md#reference-configs) and [inference](deploy.md#inference-presets) presets. To override checkpoint paths, save a child YAML beside the preset, set `extends` to the preset filename and use absolute paths.

## Slow agent

| Backend | Setup | Task prompts |
| --- | --- | --- |
| [Qwen](../configs/agent/slow/qwen.yaml) | Set `vlm.model_path` or `QWEN_MODEL_PATH` to local Qwen3-VL-8B. | Define objects and destinations in `slow.qwen.scene` and identify crops with `slow.qwen.recognition`. |
| [Astra](../configs/agent/slow/astra.yaml) | Set `OPENAI_API_KEY` and check [hosted model access](../SETUP.md#hosted-models). | Under `slow.astra`, use `plan` for ordering, `ground` for box coverage and `review` for placement checks. |

For [joint planning with local Qwen](../configs/inference/remote/garbage_sorting_slow_qwen_fast_vlm_remote.yaml), set `agents.slow.joint_intent: true`. This uses the same `slow.astra` prompts as Astra.

### Adapt a task

| Task requirement | Start from | What to change |
| --- | --- | --- |
| Fixed sorting containers | [Shared containers](../configs/tasks/garbage_sorting.yaml) | Map each category to a destination in `context.place_by`. |
| Assignments that vary by episode | [Colored baskets](../configs/tasks/fruit_vegetable.yaml) | Define basket names and aliases. Supply the mapping in the episode goal. |
| Identical containers | [Two bowls](../configs/tasks/fruit_vegetable_bowl.yaml) | Use `distinguish: left_to_right` and `as` to name them in the global view. Keep those names in wrist views. |
| An order determined by a visual cue | [Spelling](../configs/tasks/letter.yaml) | Read the cue at reset. Assign repeated letters separate blocks and slots. |

For a **fixed sorting layout**, follow the [scene planning preset](../configs/inference/remote/garbage_sorting_slow_astra_fast_vlm_remote.yaml). Set `agents.slow.plan_grounding: scene` to locate shared containers once and `subtask.inherit_reset_plan: true` to keep the planned pairs. Only reuse destination boxes with `stage_aware.seed_transport_from_reset: true` while the camera and containers stay fixed.

### Closed-loop verification

With joint planning and Fast VLM, use the [standard preset](../configs/inference/remote/classify_slow_astra_fast_vlm_remote.yaml) to advance on Fast completion alone. For visual checks, use the [closed-loop preset](../configs/inference/remote/classify_slow_astra_fast_vlm_continuous_remote.yaml) and set `closed_loop.verification.trigger` to `each_transfer` or `final`. Both modes also review failures, timeouts and retries. [Timing and retry limits](../configs/agent/slow/closed_loop.yaml) are configurable.

## Fast agent

Choose one monitor for [online inference](deploy.md#start-the-policy-and-agent). Both use [SAM 2](../SETUP.md#checkpoints) for tracking. For offline demonstrations, see [stage annotation](data.md#step-1-annotate-stages).

### Fast VLM

Run directly with the [VLM preset](../configs/inference/local/letter_slow_qwen_fast_vlm_local.yaml). Set `agents.fast.model.model_path` to local Qwen3-VL-2B. No router training is required.

Use `agents.fast.subtask_type: pick_place` for alternating actions. Fast switches to placement after a grasp and advances to the next object after placement. For a standalone action, use `single_action` and set `agents.fast.action`. Adapt the [success criteria](task_configuration.md#fast-vlm-actions) in your task YAML. The [monitor defaults](../configs/agent/fast/vlm/inference.yaml) require two votes at least 75 ms apart for camera changes and completion.

### Fast router

The router predicts stage and progress from three RGB views and [sensor history](deploy.md#observation-format). If you have a checkpoint, set `stage_source.predict.checkpoint` in the [router preset](../configs/inference/local/letter_slow_qwen_fast_router_local.yaml) to the absolute path of `best.pt` and [start the Agent](deploy.md#start-the-policy-and-agent).

#### Router training

Set `dataset.sources` in [train.yaml](../configs/agent/fast/router/train.yaml) to the original recordings with [reviewed `stage_id_gt` labels](data.md#manual-annotation) in each episode parquet. The loader derives progress from contiguous stages. Separate `stage_id_fast_vlm` proposal files are for offline export.

The reference config trains one router on 50 sorting, 80 spelling and 150 insertion episodes. Adjust `num_episodes` per source, `gpu_ids`, `multi_gpu` and `train.output_dir`. Run from the repository root.

```bash
bash scripts/train_router.sh --config configs/agent/fast/router/train.yaml
```

The checkpoint with the highest validation stage accuracy is saved to `checkpoints/router/best.pt` by default.
