# Prepare demonstration data

After [setup](../SETUP.md), annotate the stages in your recordings, then export the visual and language inputs for [policy training](pi_policy.md). If you already have a trained policy, see [deployment](deploy.md).

## Reference configs

Choose a [Slow agent](agent.md#slow-agent) and a source of stage labels. The examples use spelling and sorting. The Fast VLM presets read separate proposals, and the router presets read `stage_id_gt` from the recordings. Neither export path needs a trained router.

| Slow | Fast | Example | Data preset |
| --- | --- | --- | --- |
| Qwen | VLM | Spelling | [Generate stages and export](../configs/data/letter_slow_qwen_fast_vlm.yaml) |
| Qwen | Router | Spelling | [Use labeled stages](../configs/data/letter_slow_qwen_fast_router.yaml) |
| Astra | VLM | Sorting | [Generate stages and export](../configs/data/classify_slow_astra_fast_vlm.yaml) |
| Astra | Router | Sorting | [Use labeled stages](../configs/data/classify_slow_astra_fast_router.yaml) |

You can choose either [online monitor](agent.md#fast-agent) independently of how you labeled the demonstrations.

### Data settings

For a new task, [define the task](task_configuration.md), extend a data preset and set `task.name` to the task YAML filename without its extension. Adapt the camera mapping, stage conventions and `dataset.task_context`. Spelling reads a word from the card. Sorting uses the episode instruction from LeRobot metadata.

Set absolute [checkpoint paths](../SETUP.md#checkpoints) in each preset or in a child YAML with `extends`. For Astra, check [hosted model access and data permissions](../SETUP.md#hosted-models). Set `task.semantic_intent_injection` to match the policy training inputs. The default `both` enables highlighting and attention bias.

## Offline data processing

1. [Annotate stages](#step-1-annotate-stages) with Fast VLM or by hand. If each episode already has a valid `stage_id_gt` column, go directly to step 2.
2. [Annotate the Visual Grounded Intent Interface and Subtasks](#step-2-annotate-the-visual-grounded-intent-interface-and-subtasks) using the stages and the task definition. This produces the LeRobot dataset for policy training.

Run from the repository root. Use synchronized LeRobot v2.1 Piper recordings with `images.global`, `images.left_wrist`, `images.right_wrist`, `state`, `effort` and `actions`. Set these variables in the same shell for both steps. For manual annotation, point `DATA` to a working copy.

```bash
DATA=/path/to/recordings
RUN=outputs/spelling
GPUS=0,1,2,3
WORKERS=1
```

Use a fresh `RUN` directory. Set `GPUS=0` for one GPU. Each worker loads its own models, and `WORKERS` counts processes per GPU. For a preview, add `--limit 1` to the proposal and export commands. Keep the same recordings and episode selection across both steps.

### Step 1. Annotate stages

Choose **one** labeling method. The optional review window and manual annotation tool require PyQt5 and a display. Both methods use the [same six stage IDs](../configs/data/_base.yaml). The stage determines when the active camera or manipulation phase changes. The object name and destination come from step 2.

| Stage ID | Manipulation stage | Default view |
| --- | --- | --- |
| 1 | Free motion | Global |
| 2 / 3 | Pre-contact | Left / right wrist |
| 4 / 5 | Dexterous contact | Left / right wrist |
| 6 | Transport | Global |

#### Fast VLM proposals

Use pick-and-place demonstrations that start with a pick. Set `agents.fast.model.model_path` to local Qwen3-VL-2B in the [spelling data preset](../configs/data/letter_slow_qwen_fast_vlm.yaml). The [annotator](../src/hint/dataset_export/tools/annotate_fast_vlm.py) uses the three views, state and effort. It requires no prior stage labels or trained router.

```bash
python -m hint.dataset_export.tools.annotate_fast_vlm \
  --config configs/data/letter_slow_qwen_fast_vlm.yaml \
  --src-root "$DATA" --dst-root "$RUN/stages" \
  --gpu-ids "$GPUS" --num-workers "$WORKERS"
```

Fast alternates pick and place on completion. Global, left wrist and right wrist map to `1/2/3` during pick and `6/4/5` during place. At 30 fps the default stride of 10 samples at 3 Hz. With two-sample confirmation, the annotator moves each confirmed transition back one sample and fills in the intervening frames.

Each `$RUN/stages/episode_*.parquet` contains one `stage_id_fast_vlm` per original frame. Review wrist selection, grasp and release before export. A missed transfer can shift every later instruction. For short actions, try `--stride 5` in a fresh directory and compare against the video.

```bash
python -m hint.agents.fast.router.annotation.pattern_annotation \
  --mode review --stage-root "$RUN/stages"
```

In the review window, scan `$DATA/videos`. Use `1`–`6` to set a transition, `Delete` to remove a selected marker and `8` to save. With `--stage-root`, edits stay in the proposal directory and preserve the original episode parquet.

#### Manual annotation

Launch the [annotation tool](../src/hint/agents/fast/router/annotation/pattern_annotation.py).

```bash
python -m hint.agents.fast.router.annotation.pattern_annotation
```

Scan `$DATA/videos`, mark the first frame and each transition with `1`–`6`, then press `8` to save each episode. This writes `stage_id_gt` into the working copy's episode parquet. These recordings can also feed [router training](agent.md#router-training) directly.

<img src="../assets/pattern_annotation_UI.jpg" alt="Three camera views and a timeline of annotated stage transitions" width="70%">

### Step 2. Annotate the Visual Grounded Intent Interface and Subtasks

[Slow](agent.md#slow-agent) determines the subtask order and locates the active object or destination. The [exporter](../src/hint/dataset_export/preprocessing/prepare_dataset.py) uses the stages from step 1 to align two kinds of annotations on each frame.

- **Visual Grounded Intent Interface** — highlight the target in the active camera view and encode its location in a spatial attention map.
- **Subtask** — assign the current action as a language instruction. For example, keep `pick up the b letter block` across the wrist handoff, then switch to `place b to the target placement area` after the grasp.

For spelling, set `vlm.model_path` (Qwen3-VL-8B), `grounding.dino.checkpoint` and `tracker.sam2_checkpoint` in the data preset. Run the command that matches your stage labels. Neither command requires a router checkpoint.

**Fast VLM proposals** — pass the reviewed directory with `--stage-root` to read `stage_id_fast_vlm`.

```bash
bash scripts/preprocess.sh --config configs/data/letter_slow_qwen_fast_vlm.yaml \
  --src-root "$DATA" --stage-root "$RUN/stages" --dst-root "$RUN/both" \
  --gpu-ids "$GPUS" --num-workers "$WORKERS"
```

**Manual or existing labels** — the router data preset reads `stage_id_gt` directly from `$DATA`.

```bash
bash scripts/preprocess.sh --config configs/data/letter_slow_qwen_fast_router.yaml \
  --src-root "$DATA" --dst-root "$RUN/both" \
  --gpu-ids "$GPUS" --num-workers "$WORKERS"
```

With `both` enabled, `$RUN/both` contains three aligned outputs.

| Annotation | Where to find it | What to check |
| --- | --- | --- |
| Visual highlighting | `videos/` | Three 224 × 224 views. The active view highlights the current target. |
| Spatial attention | Three `*_semantic_grounding` columns in each episode parquet | Each 16 × 16 grid aligns with its video frame. Check the block during picking and the intended slot during placement. |
| Subtask instruction | `task_index` in each episode parquet → `meta/tasks.jsonl` | The pick instruction keeps the same letter across a wrist handoff and switches to placement after the grasp. |

### Validate an export

In `$RUN/both/render_stage_aware_summary.json`, compare `success_episode_count` with the number selected, inspect `failed_episodes` and check `patch_grid_shape` is `[16, 16]`. For Fast VLM proposals, verify `stage_column` is `stage_id_fast_vlm`. Inspect one full pick-and-place sequence using the checks above before scaling up.

Use the absolute path of the validated `$RUN/both` as `repo_id` in the [π₀.₅ training configuration](pi_policy.md#data-and-configuration).
