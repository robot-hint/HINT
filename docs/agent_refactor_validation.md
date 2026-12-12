# Agent architecture refactor validation

Validated on 2026-12-10 using the `hint` conda environment (Python 3.11,
PyTorch 2.9.1+cu128, Transformers 4.57.1).

## Dataset regression

- Source: `/dataset/robot/real_world/piper/lerobot/classify/classify_mixed`
- Reference: `/dataset/robot/real_world/piper/lerobot/classify/classify_mixed_subtask`
- Output: `/dataset/robot/real_world/piper/lerobot/classify/classify_mixed_agent_refactor`
- Configuration: `configs/data/classify_slow_qwen_fast_router_remote.yaml`
- Processing: GPU 2, three workers, original Qwen3-VL-8B, annotated stages,
  highlighting and bbox attention priors. The baseline dataset was not modified.

| Check | Result |
| --- | --- |
| Episodes / frames | 50 / 91,644 |
| Parquet files | 50/50 byte-identical |
| Videos | 150/150 byte-identical |
| Per-frame task instructions and numeric task indices | Identical |
| Attention maps | Every value identical; MAE 0 |
| Initial subtask plans | 50/50 identical |
| info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl | Parsed contents identical |
| Preprocessing quality success | Reference 46/50; output 46/50 |
| Existing failed episodes | 20, 26, 36, 39 |
| New failed episodes | None |

The export command returns exit code 1 because its existing success criterion
requires every episode to pass the quality checks. This run reproduced the same
four baseline quality failures; it completed all 50 episodes and updated metadata.
These are preprocessing quality results, not physical robot task success rates.

Detailed measurements: `outputs/agent_refactor_comparison.json`.
Run log: `outputs/render_dataset_20261210_211354.log`.
Quality reports: `outputs/render_dataset_20261210_211354_artifacts/`.

A separate fresh-process run of episode 0 using the reorganized code also
matched the reference: 2,322 frames, all attention maps, instructions and plan,
and all three video files. Output: `outputs/classify_refactor_final_smoke/`.

## Code and model interfaces

- Full suite: **212 tests passed**, plus **14 subtests**.
- Final targeted online/replay verification: **14 tests passed**.
- Qwen3-VL-2B: loaded the real local checkpoint and processed three camera images
  plus robot state from episode 0. It returned a valid stage/view/event result
  (`free_move`, global view, `continue`). This is an integration smoke test, not
  a task-accuracy or latency benchmark.
- Hosted slow backend: tested multimodal Chat Completions requests against a
  local HTTP test server, including image encoding and configured model IDs.
  An actual Astra deployment was not called; its endpoint, model ID and API key
  must be supplied through the documented configuration.
- Additional coverage includes independent slow/fast models, injected grounding
  models, event-scoped prompt caching, completion-event deduplication, runtime
  proposal commits, stale-result rejection, lazy imports and package boundaries.

See [agent architecture](agent_architecture.md) for module responsibilities,
model replacement settings, updated entry points and runtime limitations.
