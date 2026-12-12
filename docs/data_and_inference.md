# Data processing and inference configuration

Use `configs/data/` for offline LeRobot preparation and
[`configs/inference/`](../configs/inference) for the online HINT service. Both use task
definitions from [`configs/tasks/`](task_configuration.md). Run the commands below
from the repository root after [installation](../SETUP.md).

## Reference configs

Offline presets live in `configs/data/` as
`<task>_slow_<astra|qwen>_fast_router.yaml` and use server paths under `/data/`.
Online presets live in `configs/inference/local/` or `configs/inference/remote/`
and follow `<task>_slow_<astra|qwen>_fast_<router|vlm>_<local|remote>.yaml`.
`local/` uses the Piper workstation under `/mnt/hzx/`. `remote/` uses server
paths under `/data/`. Shared defaults stay in `_base.yaml`.
In offline presets the router reads recorded stages. During inference the
router predicts stages and the VLM monitor selects cameras and tracks actions.

| Task | Offline router | Online router | Online VLM monitor |
| --- | --- | --- | --- |
| `classify` | [Qwen](../configs/data/classify_slow_qwen_fast_router.yaml) · [Astra](../configs/data/classify_slow_astra_fast_router.yaml) | [Qwen remote](../configs/inference/remote/classify_slow_qwen_fast_router_remote.yaml) · [Qwen local](../configs/inference/local/classify_slow_qwen_fast_router_local.yaml) · [Astra local](../configs/inference/local/classify_slow_astra_fast_router_local.yaml) | [Qwen local](../configs/inference/local/classify_slow_qwen_fast_vlm_local.yaml) · [Astra local](../configs/inference/local/classify_slow_astra_fast_vlm_local.yaml) · [Astra remote](../configs/inference/remote/classify_slow_astra_fast_vlm_remote.yaml) |
| `letter` | [Qwen](../configs/data/letter_slow_qwen_fast_router.yaml) · [Astra](../configs/data/letter_slow_astra_fast_router.yaml) | [Qwen remote](../configs/inference/remote/letter_slow_qwen_fast_router_remote.yaml) · [Qwen local](../configs/inference/local/letter_slow_qwen_fast_router_local.yaml) | [Astra local](../configs/inference/local/letter_slow_astra_fast_vlm_local.yaml) · [Astra remote](../configs/inference/remote/letter_slow_astra_fast_vlm_remote.yaml) |
| `peg_in_hole` | [Qwen](../configs/data/peg_in_hole_slow_qwen_fast_router.yaml) · [Astra](../configs/data/peg_in_hole_slow_astra_fast_router.yaml) | [Qwen remote](../configs/inference/remote/peg_in_hole_slow_qwen_fast_router_remote.yaml) · [Qwen local](../configs/inference/local/peg_in_hole_slow_qwen_fast_router_local.yaml) | [Astra remote](../configs/inference/remote/peg_in_hole_slow_astra_fast_vlm_remote.yaml) |

Astra router presets use `OPENAI_API_KEY` and share [`astra.yaml`](../configs/agent/slow/astra.yaml).
One reset request returns the complete plan and first pick box. Offline
classify and letter read instructions from LeRobot episode metadata. Peg
uses `meta/episode_prompts.jsonl`. The three remote Astra + VLM presets use the Responses API.
The local classify Astra + VLM deployment
uses Chat Completions with `HINT_SLOW_MODEL`, `HINT_SLOW_BASE_URL` and
`HINT_SLOW_API_KEY`. See [online reasoning](agent_architecture.md#online-slow-reasoning).

## Replay Astra with the Fast VLM

Run on the server with the `hint` environment and `OPENAI_API_KEY` set.
The optional `--online` flag sends the first global image and Fast-selected
frames with the task context to the Responses API. Use only authorized data.

```bash
python scripts/eval_astra_monitor.py --episodes 4 32 --stride 3 --out outputs/classify_replay --online
python scripts/eval_astra_monitor.py --episodes 4 32 --out outputs/classify_replay --score-only
```

Select `--task classify`, `--task letter` or `--task peg_in_hole`. The default
sources are `classify_mixed`, `piper_letter_v2_big_annotation_merged` and
`peg_in_hole_v4`. Set `--dataset` to choose another source. Peg reads only the
instruction from `meta/episode_prompts.jsonl`. The other tasks read the
original episode goal. Fast chooses the camera and action transitions without
access to stage annotations. The default mode reads cached responses keyed
by frame content and prompt. Use a new output directory for a fresh online run.

Add `--export <new-directory>` to produce a LeRobot v2.1 subset or render an
existing replay without any model API calls using the following command.

```bash
python scripts/eval_astra_monitor.py --task classify --episodes 4 32 \
  --out outputs/classify_replay --export-only --export outputs/classify_samples
```

The exporter assigns contiguous episode IDs in the requested order and keeps
the original timestamps, controls, and video frame rate. Each detected mask
starts a SAM2 segment. Letter placement uses the fixed target area. A lost
track ends the current segment until reacquisition. The last instruction
continues through the idle tail with no active mask. The export includes three
highlighted H.264 videos per episode, per-frame task indices and 16×16
attention maps. Keep `replay.json` and `masks.npz` to rerender later.

Use `--score-only` to write `frames.csv` and `metrics.json`. Classification
also scores automatically after replay. The reference directories are
`_subtask_raw` and `_subtask` for classify, `_subtask_raw` and `_224_both`
for letter, and `_both` for peg. Peg reference sentences are expanded from
the recorded goal. Timing uses the recording clock and includes the last
release. Grid IoU measures nonzero patches on sampled frames with a reference
target. A wrong camera or missing result scores zero. `matched_iou` restricts
the comparison to frames with matching camera and instruction. Classification
placement pixel IoU is estimated from paired raw and highlighted videos.

## Shared agent settings

| File | Shared settings |
| --- | --- |
| [agent/slow/qwen.yaml](../configs/agent/slow/qwen.yaml) | Slow Qwen3-VL-8B model, prompt generation and grounding defaults |
| [agent/fast/vlm.yaml](../configs/agent/fast/vlm.yaml) | Fast Qwen3-VL-2B monitor, image sizes, gripper input and timing |
| [inference/local/_base.yaml](../configs/inference/local/_base.yaml) | Piper paths for slow Qwen and DINO |
| [inference/local/_vlm.yaml](../configs/inference/local/_vlm.yaml) | Piper path for fast Qwen and overrides that disable the stage predictor |

For offline monitor replay, a YAML in `configs/data/` can combine an existing
task preset with the fast model. For example, use the following file with
`scripts/eval_vlm_router.py --config`.

```yaml
extends: [classify_slow_qwen_fast_router, ../agent/fast/vlm]
```

The fast profile only sets `agents.fast`. Dataset export continues to use
the recorded stage annotations. The data and inference base files select
JSON and flat-array grounding output respectively. The local inference
presets retain task options such as `wait_for_retreat` for spelling.

A single `extends` name or a list
of names is resolved relative to the child file. Parents merge left to right,
then the child overrides them. Nested maps merge and lists replace. Check the
machine-specific paths before running. YAML values do not expand environment
variables such as `$HOME`.

## Configure the models

| Setting | Purpose |
| --- | --- |
| `vlm.model_path` | Local Qwen-VL model directory. Set it explicitly; a task override of `null` uses model-path discovery. `QWEN_MODEL_PATH` takes precedence. |
| `grounding.reset_detector` | Scene detection at reset: `dino` or `qwen`. Sorting and spelling use `dino`; peg insertion uses `qwen`. |
| `grounding.dino.checkpoint` | GroundingDINO `.pth` weights. |
| `grounding.grounder` | Target localization after reset; the supplied configs use `qwen`. This is separate from the reset detector. |
| `tracker.sam2_checkpoint` | SAM2 weights. |
| `tracker.sam2_model_cfg` | Corresponding SAM2 architecture, e.g. `configs/sam2.1/sam2.1_hiera_s.yaml` for Hiera-S. This path is inside the SAM2 package. |
| `stage_source.predict.checkpoint` | Trained pattern router `.pt`; needed for online `mode: predict`. See [router training](pattern_training.md). |

The supplied tasks can override shared model settings, so check the merged
config rather than editing only `_base.yaml`. Checkpoint downloads are described
in [SETUP.md](../SETUP.md#checkpoints).

## Offline data processing

Input datasets contain `data/chunk-*/episode_*.parquet`, all three camera videos
under `videos/chunk-*/images.{global,left_wrist,right_wrist}/`, and LeRobot
`meta/` files. The annotation workflow reads `state` and `stage_id_gt`; camera
frames must align with parquet rows.

Create `configs/data/my_classify.yaml`:

```yaml
extends: classify_slow_qwen_fast_router
vlm:
  model_path: /absolute/path/to/Qwen3-VL-8B-Instruct
grounding:
  reset_detector: dino
  dino:
    checkpoint: /absolute/path/to/groundingdino_swint_ogc.pth
tracker:
  sam2_checkpoint: /absolute/path/to/sam2.1_hiera_small.pt
  sam2_model_cfg: configs/sam2.1/sam2.1_hiera_s.yaml
```

Start with one episode:

```bash
python -m hint.dataset_export.preprocessing.prepare_dataset \
  --config configs/data/my_classify.yaml \
  --src-root /absolute/path/to/raw_dataset \
  --dst-root outputs/classify_preview \
  --semantic-intent-injection highlighting \
  --gpu-ids 0 --num-workers 1 --limit 1
```

`--gpu-ids` selects physical GPU IDs for the worker processes. Remove `--limit`
after inspecting the preview; use `--episode-ids 0,2,4` for selected episodes.
The command-line injection mode overrides `task.semantic_intent_injection`.

| Mode | Output |
| --- | --- |
| `highlighting` | Highlighted camera videos under `--dst-root`. |
| `attention` | Dataset with per-camera spatial guidance columns under `--dst-root`. |
| `both` | One dataset under `--dst-root`: highlighted camera videos plus per-camera spatial guidance columns in each episode parquet. |

Output column names are configured in `dataset.semantic_grounding_columns` in
`configs/data/*.yaml` (shared defaults in `_base.yaml`):

```yaml
dataset:
  semantic_grounding_columns:
    global: global_semantic_grounding
    left_wrist: left_wrist_semantic_grounding
    right_wrist: right_wrist_semantic_grounding
```

Use these same values in the policy's `semantic_grounding_keys`. The exporter
also registers the configured columns in `meta/info.json`. Both mode no longer
creates a separate `_attention` dataset; omit `--attention-dst-root`.

Use `render_stage_aware_summary.json` in the output directory to find failed
episodes and reasons. A successful export still needs a visual check that the
intended object and destination are highlighted.

Successful episodes also rewrite LeRobot `meta/tasks.jsonl`, `episodes.jsonl`,
and per-row parquet `task_index` from the active subtask. The `task` string is
the policy instruction for that timestep, not the long-horizon episode prompt:
`pick up the apple` while the hand is empty, `place apple to the pink basket`
once the object is held. Do not run episode-level
`annotate_prompt_to_lerobot` after this export; it would flatten `task_index`
back to a constant.

**Offline masks:** the batch exporter uses SAM2 video propagation for normal
segments, even when the offline config says `tracker.backend: bbox_mask`.
Task-level `render: area` uses a rectangle instead. To segment a basket, leave
that setting unset and locate the destination on the current frame; see
[task highlighting](task_configuration.md#highlighting).

### Episode instructions for peg insertion

Peg insertion is a *fixed* two-step task whose selected block color and peg
shape change every episode. Sorting and spelling recover that identity at reset
from the scene, so they default to `dataset.task_context.source: none`. Peg
needs a per-episode sidecar.

The peg config requires `meta/episode_prompts.jsonl` inside the source dataset.
Each row provides the episode instruction and the selected object attributes:

```json
{"episode_index": 0, "instruction": "place the green rectangular block into the black rectangular slot, then insert the white circular peg into the circular hole in the green rectangular block", "selected_block_color": "green", "selected_peg_shape": "circular"}
```

`dataset.task_context.source: jsonl` reads this file; `fields` lists the additional
attributes to pass to the task. To use a file elsewhere, pass
`--task-context-file /absolute/path/to/episode_prompts.jsonl`. Relative sidecar
paths resolve against the source dataset. `source: lerobot` reads instructions
from `meta/episodes.jsonl`.

If another task needs the same kind of per-episode prompt sidecar, follow the
peg-in-hole annotator: it keeps the finish-frame / empty-hole visual pipeline,
but reads the output path, instruction field, camera key, stage column, and
color/shape vocabulary from the data config plus
[`configs/tasks/peg_in_hole.yaml`](../configs/tasks/peg_in_hole.yaml).

```bash
python -m hint.dataset_export.tools.annotate_peg_in_hole_prompts \
  --dataset-root /absolute/path/to/lerobot_dataset \
  --config configs/data/peg_in_hole_slow_qwen_fast_router.yaml
```

The command writes `<dataset-root>/meta/episode_prompts.jsonl` by default
(`dataset.task_context.path`), plus labeled finish frames under `check_images/`
for review. Set `dataset.task_context.write_to_lerobot: true` (or pass
`--write-to-lerobot`) to copy those instructions into `tasks.jsonl` /
`episodes.jsonl` and parquet `task_index` on the **source** dataset so reset
can parse the episode plan. After stage-aware rendering, `task_index` is
per-frame subtask text; do not run `annotate_prompt_to_lerobot` on the
rendered dataset.

## Online inference

Create `configs/inference/my_classify.yaml`. Set the same Qwen, DINO, and SAM2
paths as above, plus the trained router checkpoint:

```yaml
extends: remote/classify_slow_qwen_fast_router_remote
output:
  root: outputs
  log_dir: outputs/logs
vlm:
  model_path: /absolute/path/to/Qwen3-VL-8B-Instruct
grounding:
  reset_detector: dino
  dino:
    checkpoint: /absolute/path/to/groundingdino_swint_ogc.pth
tracker:
  backend: sam2_memory
  sam2_checkpoint: /absolute/path/to/sam2.1_hiera_small.pt
  sam2_model_cfg: configs/sam2.1/sam2.1_hiera_s.yaml
stage_source:
  mode: predict
  predict:
    checkpoint: /absolute/path/to/pattern/best.pt
deploy:
  infer_mode: sync
```

```bash
CUDA_VISIBLE_DEVICES=0 \
REASONING_AGENT_CONFIG=configs/inference/my_classify.yaml \
python -m hint.serving.api_server
```

The service listens on port 8000 and loads models at startup. Open
`http://127.0.0.1:8000/docs` for the current request and response schemas.
`GET /health` reports readiness, `POST /reset` initializes an episode from its
global image and robot state, and `POST /step` processes subsequent frames.
One service process maintains one active episode.

| Setting | Effect |
| --- | --- |
| `task.semantic_intent_injection` | `highlighting`, `attention`, or `both`. |
| `task.model_input_resolution`, `output_resolution` | Policy input and returned image sizes; the supplied π₀.₅ setup uses `[224, 224]`. |
| `tracker.backend` | `sam2_memory` tracks masks with history; `sam2` segments each frame from a box; `bbox_mask` produces rectangular masks. |
| `grounding.ground_every_step` | Re-run localization on each active step; increases model calls. |
| `stage_aware.stage_stability_frames` | Number of consistent stage predictions before switching. |
| `stage_aware.free_move_grounding_delay_frames` | Delay initial approach grounding while the arm clears the view. |
| `stage_aware.skip_stages` | Stages excluded from highlighting and attention guidance. |
| `deploy.infer_mode` | Start with `sync`. Background tracking additionally needs a camera service at `deploy.img_url`. |

The Piper client sends `robot_state` as a JSON array of 14 values. Supply effort
or explicit low-dimensional inputs for a router trained with state and effort.
For the trained router, `low_dim_window` is a 12×28 JSON array ordered oldest to
newest. Build it at the training sampling rate. Without a window, the
trained router repeats the current observation to fill its input.

Both monitors rely on the deployment client for sensor history. Configure
`lowdim_provider.history_len` and `lowdim_provider.fps` on Piper (12 rows
at 30 Hz by default). Match `agents.fast.window_fps` on the VLM monitor.
Send the latest window on every request to enable motion-based decisions.

The stage-free sorting and spelling monitors ignore effort by default.
Insertion monitoring can set `agents.fast.use_force` to read joint and jaw
torques from the existing Piper window. Set it to `false` to omit torques
from Qwen and the decision rules. A state-only 12×14 window also works. See
[contact tracking](agent_architecture.md#contact-tracking-and-spelling)
for the placement handoff and missing-signal behavior.
See the [monitor interface](agent_architecture.md#monitor-interface-and-piper-deployment)
for input units, update cadence, debounce and the meaning of `route_key`,
`progress_scope` and `needs_reasoning`.

Images in responses are base64-encoded (JPEG by default). Attention modes also
return per-camera `semantic_grounding`. The action policy consumes these outputs;
see [π₀.₅ serving](pi_policy.md) for the integrated client.
