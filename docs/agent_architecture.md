# HINT agent architecture

The code follows the paper's slow–fast intent management and grounded intent
steering. Action-policy implementations remain in `policy/pi/`; their integration
entry point remains `policy/pi/agent_policy/server_agent_piper_stage.py`.

## Responsibilities

| Component | Location | Responsibility |
| --- | --- | --- |
| Slow agent | `src/hint/agents/slow/agent.py` | Initialize the task, resolve event-scoped target phrases, propose semantic revisions |
| Task manager | `agents/slow/task_manager/` | Scene understanding and task selection with task-specific templates |
| Semantic grounder | `agents/slow/semantic_grounder/` | Candidate selection, semantic verification and target localization |
| Fast agent | `agents/fast/agent.py` | Combine routing, monitoring events and intent maintenance |
| Router | `agents/fast/router/` | Scheduler network or compact VLM; owns network training, data, annotation and evaluation |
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

To use Qwen3-VL-2B for the fast monitor:

```bash
REASONING_AGENT_CONFIG=configs/inference/reasoning_agent_classify_vlm.yaml \
python -m hint.serving.api_server
```

The added configuration is:

```yaml
agents:
  fast:
    backend: vlm
    max_new_tokens: 256
    model:
      backend: local
      model_path: /data/checkpoints/base_models/Qwen3-VL-2B-Instruct
      model_class: auto
```

It consumes all available camera views, robot state, task instruction and active
target, returning stage, progress, confidence, selected cameras and an event.
`stage_source.mode: predict` enables it; annotation mode deliberately continues
using dataset labels. Output schema errors are surfaced rather than silently
replacing failed model output with a guessed stage.

To use a hosted model (including an Astra deployment exposing multimodal Chat
Completions) for slow reasoning, select
`configs/inference/reasoning_agent_classify_astra.yaml` and set
`HINT_SLOW_BASE_URL`, `HINT_SLOW_MODEL`, and `HINT_SLOW_API_KEY` in the environment.
The URL includes the API prefix, such as `/v1`, but not `/chat/completions`.
Use the actual model identifier provided by your deployment; no Astra model ID
or provider endpoint is assumed by the code. Images are sent to that endpoint
only when this backend is explicitly configured and called.

The transport follows the [Chat Completions API](https://developers.openai.com/api/reference/resources/chat).
`minimum_completion_tokens` reserves space for reasoning-model output even when
a task prompt requests a short label. `token_limit_field`, `extra_body`, and
`timeout` are configurable for deployment-specific options. For unauthenticated
local compatible servers, set `api_key_env: ""`.

Slow and fast model settings are independent. You can also inject an object
implementing `VisionLanguageModel` into `SlowAgent(config, model=...)` or
`VLMStagePredictor(config, model=...)`, without changing task code. Backend binding
uses a context variable for nested recognition and grounding calls.

## Events and state

- View changes and grounding loss maintain the existing semantic target.
- Explicit completion or failure events can ask the slow agent for an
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
  --config configs/data/reasoning_agent_classify.yaml \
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
