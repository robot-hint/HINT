# HINT agent architecture

The code follows the paper's slow–fast intent management and grounded intent
steering. Action-policy implementations remain in `policy/pi/`; their integration
entry point remains `policy/pi/agent_policy/server_agent_piper_stage.py`.

## Responsibilities

| Component | Location | Responsibility |
| --- | --- | --- |
| Slow agent | `src/hint/agents/slow/agent.py` | Initialize the task, resolve event-scoped target phrases, propose semantic revisions |
| Online VLM | `agents/slow/online_vlm_joint.py` | Plan the episode from the first image and goal, then locate each target on demand |
| Task manager | `agents/slow/task_manager/` | Scene understanding and task selection with task-specific templates |
| Semantic grounder | `agents/slow/semantic_grounder/` | Candidate selection, semantic verification and target localization |
| Fast agent | `agents/fast/agent.py` | Combine routing, monitoring events and intent maintenance |
| Monitoring | `agents/fast/monitor/` | Qwen and trained pattern inference |
| Router | `agents/fast/router/` | Pattern network training, data, annotation, stabilization and evaluation |
| Intent manager | `agents/fast/intent_manager.py` | Maintain the committed target in routed views |
| Tracking | `agents/fast/tracking/` | Per-camera tracking state, SAM2 propagation and reacquisition |
| Shared tools | `tools/` | Local VLM generation, hosted model transport and detector backends |
| Grounded intent interface | `interface/` | Highlight images and construct visual attention priors |
| Runtime | `runtime/` | Compose agents, own session state and commit versioned results |
| Tasks | `tasks/` | Declarative task specifications, parsers and domain-specific hooks |

The semantic grounder and tracker are visible parts of their respective agents.
Reusing a model backend does not move their decision logic into the tools layer.

`core/contracts.py` defines `SlowAgentProtocol`, `FastAgentProtocol`,
`SemanticIntent`, `IntentProposal`, `GroundingSnapshot` and monitoring events.
The model contract is `VisionLanguageModel.generate(images, prompt,
max_new_tokens=...) -> str`. Agent code interprets the model's output; transport
code does not know about sorting, letters or insertion.

## Replace models

Existing YAML files retain their original behavior. The slow model defaults to
`vlm.model_path`; the fast model defaults to the trained router, or annotated
stages for offline export. No new model is loaded simply by importing a package.

### Sorting with Qwen3-VL-2B

```bash
REASONING_AGENT_CONFIG=configs/inference/classify_slow_qwen_fast_vlm_remote.yaml \
python -m hint.serving.api_server
```

`agents.fast.mode: pick_place` selects `agents/fast/monitor/vlm_monitor.py`.
The fast path needs no stage table or trained pattern checkpoint. The trained
predictor lives in `agents/fast/monitor/router_monitor.py`. The old import
paths still work. Recognition at reset and fallback grounding use the slow model.

The global image gets a 384-pixel long side, each wrist 160 pixels, aligned
to Qwen's merged patch grid. Two questions share one batched forward pass.
One scores the available camera IDs, the other scores progress digits 0 through 9.

- The policy sees one instruction such as `pick up the apple` throughout
  approach, occlusion and grasp. The default view is global. A frozen global
  track proposes a wrist using Qwen's scores. A gripper opening to at least
  40 mm proposes its own wrist. Both triggers use the same debounce.
- On the opening handoff, SAM2 uses a box and a positive point between the
  fingers. The coordinates in `tracker.wrist_seed` assume the Piper mounts.
  Set that key to `null` for uncalibrated mounts. A mask outside the configured
  area range triggers slower semantic grounding.
- Progress combines Qwen's expected digit (35%) and elapsed motion time
  relative to `pick_seconds` or `place_seconds` (65%). Pauses longer than a
  second stop the timer. Gripper observations provide additional lower bounds.
  Camera changes preserve monotonic progress and target identity.
- Jaw contraction with lift or a sustained partial closure ends the pick.
  The next instruction, e.g. `place apple to the pink basket`, starts at zero
  and tracks the destination globally. Reopening followed by closing empty
  advances the object cursor. These cues depend on the robot's grasp and
  release convention. They do not verify physical success independently.

### Monitor interface and Piper deployment

Both backends expose `FastAgent.monitor.update(MonitorInput) -> MonitorPrediction`
and `reset()`. The contracts live in `hint.agents.fast.monitor`. The trained
classifier proposes a stage for the router to stabilize. The pick/place monitor
stabilizes its own camera and completion decisions. An observation describes
the action just scored. The runtime advances the plan before publishing the
response. Existing `predict()` entry points remain available.

The deployment client sends multipart form data. Keep one active episode per
HINT runtime. Call `/reset` before the first observation of each episode.

| Input | Source and meaning |
| --- | --- |
| `global_image`, `left_wrist_image`, `right_wrist_image` | Current JPEGs. Global is required. Only available wrists are candidates. |
| `robot_state` | JSON array of 14 finite floats. Each arm contributes six joint angles in radians and jaw width in metres, left first. Indices 6 and 13 are the jaws. |
| `low_dim_window` | Optional JSON matrix in chronological order. Piper sends 12 rows resampled at 30 Hz. Each row holds 14 states with an optional 14 effort values appended. Match `agents.fast.window_fps` to the client. |
| `prompt` | Optional episode prompt. The server resolves the active instruction, object and destination from the plan. |
| Tracking and time | HINT reads the last committed tracker state and a monotonic server clock. The current client sends no image timestamp, window age or frame sequence number. |

Only `/pattern` and the combined `/step` advance the monitor. Use one of them
per observation. `/reason` grounds the current target and `/render` updates the
track on the policy frame. Neither adds votes. A repeated POST counts as a new
observation. The server cannot identify duplicate captures from this client.

The shared HTTP schema is `hint.serving.monitor.MonitorStatus`. For example,
a confirmed handoff within one pick can return these fields from `/pattern`.

```json
{
  "episode_id": "example",
  "intent_version": 1,
  "route_key": "1/action/left_wrist",
  "instruction": "pick up the apple",
  "prompt": "the apple",
  "progress_scope": "subtask",
  "progress": 0.68,
  "cameras": ["left_wrist"],
  "event": "view_changed",
  "needs_reasoning": true,
  "stage_id": null,
  "stage": "1/action/left_wrist"
}
```

- Compare the opaque `route_key` within one episode to detect a confirmed
  camera or intent change. A handoff preserves `intent_version` and progress.
  Grounding may increment `epoch` while keeping the same route.
- Check `needs_reasoning` even on a stable route. The deployed
  `hint_to_agent.PatternMonitor` returns early on empty `stage`, so the VLM
  `/pattern` response also copies the key into that legacy field.
  `stage_id` stays null. Trained routing keeps its original stage name and ID.
- `/pattern` adds `event` and `monitor_ms`. A `subtask_completed` event
  describes the previous action. The response already carries the next
  instruction and progress zero. After the final placement, the instruction
  is empty, the route is idle and progress is one.
- `progress_scope` is `subtask` for pick/place and `stage` for the trained
  classifier. Use `instruction` for the policy when `pass_instruction_to_policy`
  is true. The shorter `prompt` names the grounding target.

The adaptive Piper config uses `pattern_hz=10`, `confirm_frames=1` and a 1 s
same-route grounding retry interval. HINT owns debounce. The router and VLM
share the consecutive-candidate counter and minimum dwell check. A VLM change
needs at least two observations spanning 75 ms. Opening and wrist candidates
accumulate together. A single jaw spike cannot latch the arm or impose the
opening progress floor. A contrary observation clears the candidate. A missing
active image forces an available view immediately.
Completion also needs prior progress of 0.55 or four consecutive positive
observations. This gate never delays a camera change.

With `use_force: false`, Qwen sees only the state columns. The dense window supplies jaw ranges and
angular travel since the latest action boundary or gap, clipped using the
configured sampling rate. HINT also retains at most eight observed states
over 0.8 s. It supplies jaw sequences, joint changes, previous confirmed view,
tracking status, progress and motion time. A gap over 0.5 s clears pending
votes and short histories and excludes that gap from active time. An action
change or reset clears the action history. A camera switch preserves it.

### Contact tracking and spelling

Choose a task-specific configuration in `configs/inference/`. All three use
the same `MonitorInput`, one active pick or placement and a single Qwen2B
forward pass per update. They require no stage labels at runtime.

| File | Behavior |
| --- | --- |
| `classify_slow_qwen_fast_vlm_remote.yaml` | Track the basket globally throughout placement. |
| `letter_slow_qwen_fast_vlm_remote.yaml` | With `wait_for_retreat`, keep the placement active through withdrawal from the board. An open jaw can start the next pick after the arm retreats and reaches again. |
| `peg_in_hole_slow_qwen_fast_vlm_remote.yaml` | With `contact_tracking`, carry the block or peg in global view. Switch to the carrying wrist for slot alignment or insertion after lowering and slowing. |

For insertion, `transport_contact` and `dexterous_contact` are two parts of
the **same** placement in the reference data. The VLM monitor preserves
`instruction`, `intent_version` and progress across the switch. The wrist
tracks the placement target. The between-fingers box used for a pick is
disabled during placement. Release must be followed by re-closing the jaw.
The peg configuration accepts a 4 mm minimum grip to accommodate thin pegs.
The time priors are 12 s per pick and 7 s per placement. These settings
depend on the Piper mounting, grasp motion and task layout.

Set `agents.fast.use_force` to enable effort feedback. This is independent
of `contact_tracking`. The deployed Piper adapter exposes two groups of six
joint torques and one jaw torque in N·m. These values include gravity and
motion effects and cannot establish insertion success by themselves.
The service accepts a current 14-value `effort` field, a combined 28-value
`low_dim` vector or the existing 12×28 window. The explicit vector takes
precedence. Without it, the monitor uses the median of the last three
torque samples at 30 Hz, clipped to the current action. State-only windows
remain valid. With feedback disabled, effort is excluded from both the VLM
prompt and the decision rules.

The history prompt includes both arms' torque values. A stable jaw under
load can support grasp confirmation. During placement the monitor checks
lowering and slowdown over at least 250 ms. A sustained slowdown, Qwen's
preference for the carrying wrist, or a drop in elbow load while holding
the object can propose a handoff. The usual camera debounce still applies.
A frozen global track can also propose the carrying wrist. When no torque
is available, motion and image evidence remain available.

### Replaying the three validation splits

```bash
for task in sorting spelling peg_in_hole; do
  python scripts/eval_vlm_router.py --task "$task" --stride 3 \
    --out "outputs/${task}_10hz.json"
done
for flag in --use-force --no-use-force; do
  python scripts/eval_vlm_router.py --task peg_in_hole --stride 3 "$flag" \
    --out "outputs/peg_${flag}_10hz.json"
done
```

The replay reads the dataset paths and validation IDs from the joint
checkpoint's `config.json` and `split.json`. Use `--config` to override
the task default, for example to run the original sorting configuration
on spelling or insertion. Spelling uses the cached episode-level
`target_word` from the sibling `_stage_rendered/render_stage_aware_summary.json`.
Insertion uses the block, slot, peg and hole named by the episode prompt.
Only raw dataset images are provided to the monitor. An extra final video
frame in each spelling episode has no state row and is ignored.
Reference progress is normalized over each merged action. Pre-contact
selects the corresponding wrist, transport selects global, and dexterous
contact selects the corresponding wrist. These labels measure agreement
with the recorded routing convention. The trained checkpoint comparison
uses its raw camera predictions before optional deployment rendering skips.

#### Validation results at 10 Hz

These are causal replays of the validation episodes in `joint_three_tasks`.
The weights stayed frozen. The recordings informed the prompts, timing priors
and Piper thresholds, so new episodes are needed for an independent estimate.
The monitor combines Qwen with proprioception and temporal rules. Wrist recall
counts the fraction of annotated wrist frames assigned to the correct side.
MAE measures absolute progress error on a 0–1 scale within the merged action.

| Dataset | Episodes | Frames | Pattern camera | Monitor camera | Monitor wrist recall | Progress MAE | Actions counted / reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classify_mixed` | 5 | 2,870 | 97.21% | 96.90% | 95.47% | 0.0892 | 54 / 54 |
| `piper_letter_v2_big_annotation_merged` | 8 | 3,742 | 96.10% | 96.47% | 86.66% | 0.1575 | 54 / 54 |
| `peg_in_hole_v4_5_merged` without torque | 15 | 6,220 | 94.45% | 91.09% | 87.24% | 0.1131 | 60 / 60 |
| Same insertion episodes with torque | 15 | 6,220 | 94.45% | 91.30% | 87.91% | 0.1145 | 60 / 60 |

With the task defaults, the action index matched on 97.91% of sorting frames,
92.89% of spelling frames and 97.57% of insertion frames. No predicted
action had decreasing progress. Completion counts measure plan advancement.
They cannot verify physical grasp or insertion success. The sorting configuration
on spelling missed two completions in episode 66 when the jaw remained open.
Waiting for withdrawal reduced spelling progress MAE from 0.2723 to 0.1575.

| Insertion routing | Transport, global (1,448 frames) | Dexterous contact, correct wrist (810 frames) |
| --- | ---: | ---: |
| Pattern | 95.23% | 89.38% |
| Sorting configuration | 99.52% | 0.62% |
| Insertion configuration without torque | 86.12% | 89.01% |
| Insertion configuration with torque | 86.12% | 90.99% |

Early wrist handoffs during transport account for most of the remaining
gap to Pattern. Two segments also warrant label review. In episode 5 at
frames 630–730 and episode 54 at frames 234–403, the reference selects
the right wrist while the left jaw is open and the right jaw remains closed.
All metrics above retain the original annotations.

An isolated RTX PRO 6000 probe discarded 20 warmup updates and timed the next
200 updates per configuration. Median and P95 latency in milliseconds were
57.3 and 65.3 for sorting (episode 2), 62.2 and 65.1 for spelling (episode 5),
63.7 and 68.4 for insertion without torque, and 65.8 and 72.2 with torque.
The insertion runs alternated order on identical frames from episode 52.
These timings include image resizing, history, Qwen scoring of both questions
and decision logic. They exclude transport, grounding, tracking and policy.

### Sorting replay and prompt comparison

```bash
for prompt in visual gripper state history; do
  python scripts/eval_vlm_router.py --prompt "$prompt" --stride 3 \
    --out "outputs/pick_place_${prompt}.json"
done
```

The script reads the ordered pick/place sentences from the sibling
`classify_mixed_subtask_raw/meta/episodes.jsonl` and uses generic instructions
when missing. Only observed completion advances the plan. Reference progress
is calculated **after** merging adjacent approach and grasp frames, using
one linear ramp per complete action. The idle tail after the last transfer
is excluded. The pattern checkpoint gets its native state and effort history
for camera comparison. Its per-stage progress has a different meaning.

`raw` measures model scores before temporal filtering and gripper rules.
`visual` omits state from the questions, `gripper` adds the gripper description
and `state` also includes joint positions and aperture. The default `history`
adds recent motion, tracker status and elapsed time. All variants retain
the same state-based plan scheduling. Timings cover resizing, Qwen and decision
logic, excluding the first call, tracker, grounding, transport and policy.

On the local RTX PRO 6000, the history prompt replay at 10 Hz covered 2,870
frames from episodes 2, 4, 18, 23 and 36. Missing plan entries required
generic instructions on 673 frames. The same recordings informed the Piper
thresholds, so use fresh episodes to measure generalization. No weights were
updated. This comparison uses recorded views and state without live tracker
feedback. The baseline uses the checkpoint's raw stage outputs.

| Method | Camera accuracy | Correct wrist on wrist frames | Action progress MAE |
| --- | ---: | ---: | ---: |
| Pattern checkpoint | 97.21% | 92.68% | Different progress scale |
| Qwen with history before filtering | 79.93% | 6.27% | 0.247 |
| Qwen with history and state rules | 96.90% | 95.47% | 0.089 |

All five completion counts matched, totaling 54 actions. Progress never
decreased within a predicted action. Of 54 predicted view transitions, 52
matched the annotated destination within 500 ms, with mean absolute timing
error 138 ms. Two switches and two references remained unmatched. A single-worker
run before the final jaw spike filter took 61 ms at the median and 64 ms at
P95 after a 655 ms first call. A verification run with four concurrent
workers on separate GPUs took 63 ms at the median and 126 ms at P95.
The final filter left all 2,870 camera choices unchanged. The service warms
Qwen on startup.

A separate local Uvicorn replay used the actual Piper client, recorded
images, known initial boxes and SAM2. Across 72 warmed requests, median
`/pattern` round trip including JPEG encoding was 74 ms, P95 was 84 ms
and P99 was 138 ms. This excludes separate `/reason`, `/render` and policy
calls. The test used sequential requests on loopback. Deployment contention,
camera acquisition and robot execution can change the achieved rate.
Camera labels measure routing agreement. They do not directly measure
occlusion, segmentation quality or grasp success.

### Online slow reasoning

For Astra with the router, set `OPENAI_API_KEY` in the process environment. Optionally set
`OPENAI_BASE_URL` to an API prefix such as `https://api.openai.com/v1`.
The classify, letter and peg-in-hole router presets in both directories
inherit the following settings from [`configs/_astra.yaml`](../configs/_astra.yaml).

```yaml
agents:
  slow:
    plan_grounding: first
    plan_max_new_tokens: 2048
    max_new_tokens: 512
    model:
      backend: online_vlm
      api: responses
      model: gpt-6-astra
      reasoning_effort: low
      minimum_completion_tokens: 512
      timeout: 25
```

```bash
REASONING_AGENT_CONFIG=configs/inference/peg_in_hole_slow_astra_fast_router_remote.yaml \
python -m hint.serving.api_server

python -m hint.dataset_export.preprocessing.prepare_dataset \
  --config configs/data/peg_in_hole_slow_astra_fast_router_remote.yaml \
  --src-root "$DATASET" --dst-root "$OUTPUT" --state-column state \
  --global-render-mode block_mask --gpu-ids 0 --num-workers 1 --limit 2
```

These commands send selected frames and task context to the configured API.
Responses requests use JPEG, high detail and `store: false`. To change deployments
set `model` or `model_env`, `base_url` or `base_url_env`, and `api_key_env`.
For a Chat Completions endpoint use `api: chat_completions`. The existing
`backend: chat_completions` form and the environment variables in
`configs/inference/classify_slow_astra_fast_vlm_remote.yaml` remain supported.
`minimum_completion_tokens` reserves a budget for reasoning when a prompt
asks for a short label. Use `extra_body` for provider-specific settings.

With `backend: online_vlm`, the slow agent uses `OnlineVLMJoint` by default.
The Astra configurations bypass the local task manager and its task templates.

Set `agents.slow.plan_grounding` in the inference or export config to control
what the model returns with the full plan at reset. Later requests are
selected by the fast agent's events in all three modes.

| Mode | Global boxes requested during planning | First global acquisition |
| --- | --- | --- |
| `separate` (when omitted) | None | Another call on the routed frame |
| `first` (Astra router presets) | First pick | Reuse the box when valid |
| `all` | Visible stationary picks and destinations | Reuse a valid box until a new decision supersedes it |

Use `configs/inference/peg_in_hole_slow_astra_fast_router_remote.yaml` to try
`first`. In both joint modes, `POST /reset` returns `status` and an ordered
`subtasks` array. Each item has `instruction`, `object_to_pick`, `destination`
and optional `pick_box` and `destination_box` fields in global image coordinates
`[x1, y1, x2, y2]` normalized to 0–1000. The model marks the two targets
within each command. The server strips those markers for the policy.
The `separate` mode retains the status-only response.

The runtime compares the reset crop with the current global crop at 8×8
resolution. If any RGB channel has a mean absolute difference above 24,
it requests a fresh box. This heuristic can miss similar-looking replacements.
Missing or invalid boxes and wrist views also require current-frame grounding.
Tracking loss or execution failure discards the remaining boxes.

1. At `/reset`, send a global image and the original goal in `prompt` or
   `task_context.instruction`. The model chooses the number and order of
   transfers, the action sentence and both targets. The server rejects
   missing goals with HTTP 400 and unusable model plans with HTTP 502.
2. The runtime stores the plan in `TaskState`. A confirmed switch schedules
   one joint call on the next routed image. Astra receives the goal, completed
   transfers, draft instruction and current role. It returns one updated
   instruction with both target names and a box for the current role. Only
   that transfer is updated. Its reset boxes are discarded.
3. The pick/place monitor confirms both pick → place and place → next pick.
   Only the latter advances the transfer index. The stage router confirms
   a transfer on explicit completion or when the cursor advances after
   contact. An ordinary stage change can switch the visual target to the
   destination while keeping the same instruction.
4. Offline export uses recorded stages to advance the same plan and writes
   the model sentence for each frame to `meta/frame_instructions/` and the
   dataset task index.

| Fast event or state | Pending `reasoning_request` | Effect |
| --- | --- | --- |
| Confirmed `subtask_completed` with another action | `plan_and_ground` | Update the active instruction and locate its target in one call |
| View change, tracking loss, execution retry or missing box | `ground` | Locate the committed target in the routed camera |
| Valid track, deferred acquisition or finished episode | `null` | No slow call due |

`/pattern` reports the pending operation when `needs_reasoning` is true.
Repeated polls preserve it until `/reason` receives the routed frame. Use
the updated `instruction` and `prompt` from `/reason` or `/render` for policy
execution. The synchronous `/step` handles both operations internally.
If the joint response is unusable, the draft instruction remains active.
A valid instruction with a missing box still becomes active. Subsequent
retries use only the semantic grounder after `agents.slow.intent_retry_frames`
frames (default 5). The grounder converts validated 0–1000 boxes to pixels
for SAM2.

Slow and fast model settings are independent. You can also inject an object
implementing `VisionLanguageModel` into `SlowAgent(config, model=...)` or
`VLMStagePredictor(config, model=...)`, without changing task code. Backend binding
uses a context variable for nested recognition and grounding calls.

## Events and state

- View changes and grounding loss maintain the existing semantic target.
- With the local task manager, completion or failure events can ask the slow agent for an
  `IntentProposal`, validated and committed by the runtime.
- The original stage-transition completion heuristic remains the default for
  reproducibility. It lives in `agents/fast/completion.py` and is not a universal
  definition of task success.
- Generated target phrases are cached within the current task/target/role. A
  failure or completed-subtask event clears the cache.
- Grounding results carry episode ID, intent version and frame ID. Old episode,
  old intent and older-frame results are rejected at the commit boundary.

The HTTP service remains single-session. Semantic decisions execute synchronously
at event boundaries; optional background tracking keeps the existing image-bus
behavior. This migration does not claim uninterrupted robot execution during a
remote reasoning request. Action-policy processes stay separate from HINT.

## Compatibility and verification

Python entry points now use the `hint` namespace:

```bash
python -m hint.agents.fast.router.train --config configs/pattern/train_fruit.yaml
python -m hint.dataset_export.preprocessing.prepare_dataset --help
python -m hint.serving.api_server
```

Configuration file locations, trained router tensor names, dataset fields and
HTTP routes are preserved. `/step` also exposes `episode_id` and `intent_version`.
No legacy top-level import aliases are installed; update external imports from
`pattern`, `perception`, `task`, etc. to their new locations.

The default attention prior remains **bbox coverage derived from the tracked
mask**, preserving the existing dataset. This is distinct from direct mask
coverage in the paper equation; changing that default would be an algorithm
change rather than a behavior-preserving migration.

Run unit and replay tests with `python -m pytest -q`. The agent contract and package layout tests in `tests/`
covers model transport, independent model selection, VLM monitoring, event
routing, prompt caching and rejection of stale results. The remaining local tests additionally exercises the existing dataset and policy behavior.

Full dataset comparison:

```bash
python -m hint.dataset_export.preprocessing.prepare_dataset \
  --src-root /dataset/robot/real_world/piper/lerobot/classify/classify_mixed \
  --dst-root /dataset/robot/real_world/piper/lerobot/classify/classify_mixed_agent_refactor \
  --config configs/data/classify_slow_qwen_fast_router_remote.yaml \
  --gpu-ids 2 --num-workers 3 --state-column state --global-render-mode block_mask

python scripts/compare_processed_datasets.py \
  --reference /dataset/robot/real_world/piper/lerobot/classify/classify_mixed_subtask \
  --candidate /dataset/robot/real_world/piper/lerobot/classify/classify_mixed_agent_refactor \
  --output outputs/agent_refactor_comparison.json
```

The comparison checks every parquet row and attention map, hashes videos for exact equivalence (decoding and sampling RGB when bytes differ), and compares plan/quality reports.
`task_index` is decoded through each dataset's task table: differing numeric IDs
are reported separately from differing actual instructions.

The completed regression results are recorded in [refactor validation](agent_refactor_validation.md).
