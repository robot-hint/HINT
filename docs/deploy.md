# Deploy HINT

After [setup](../SETUP.md), choose an inference preset and a [trained policy](pi_policy.md#inference) for the same task. The walkthrough uses Qwen with Fast VLM for spelling.

## Inference presets

| Slow | Fast | Example | Inference preset |
| --- | --- | --- | --- |
| Qwen | VLM | Spelling | [Local](../configs/inference/local/letter_slow_qwen_fast_vlm_local.yaml) |
| Qwen | Router | Spelling | [Local](../configs/inference/local/letter_slow_qwen_fast_router_local.yaml) |
| Astra | VLM | Sorting | [Remote](../configs/inference/remote/classify_slow_astra_fast_vlm_remote.yaml) |
| Astra | Router | Sorting | [Local](../configs/inference/local/classify_slow_astra_fast_router_local.yaml) |

Set `task.name` to your [task definition](task_configuration.md) and `visual_steering_interface.mode` to the `task.semantic_intent_injection` mode used during [data export](data.md#data-settings). The default `both` uses visual highlighting and attention bias.

Use absolute [checkpoint paths](../SETUP.md#checkpoints). [Fast VLM](agent.md#fast-vlm) requires local Qwen3-VL-2B. The [Fast router](agent.md#fast-router) requires a trained `best.pt`. For Astra, check [hosted model access and data permissions](../SETUP.md#hosted-models) before sending observations.

## Online inference

The robot deployment client sends observations to the Agent's FastAPI service. The Agent calls the policy over a persistent WebSocket and returns actions in the HTTP response. Slow and Fast run inside the Agent.

| Caller → receiver | Default endpoint | Data exchanged |
| --- | --- | --- |
| Robot → Agent | HTTP `POST http://<agent-host>:8000/infer` | Multipart images, sensor history and episode goal → JSON status and optional actions |
| Agent → Policy | WebSocket `ws://127.0.0.1:8001` | MessagePack observation → action chunk |
| Agent → robot image service (optional) | HTTP `GET http://127.0.0.1:8767/api/dagger/images` | Background tracking pulls a dictionary of camera names and RGB arrays |

The default synchronous loop needs no listening port on the robot. Only `deploy.infer_mode: background` uses the [DAGGER image service](../src/hint/runtime/background.py). Set `deploy.img_url` to its trusted base URL and `deploy.view_map` for custom camera names. The client decodes pickled responses.

### Start the policy and Agent

Open two terminals at the repository root with the HINT environment active. The example puts both servers on the same host.

**1. Policy on GPU 1.** Set `CONFIG` and `CHECKPOINT_DIR` in [inference.sh](../policy/pi/inference.sh) to the [training recipe and saved step](pi_policy.md#inference). Wait for the [policy server](../policy/pi/agent_policy/server_hint_piper.py) to finish warmup.

```bash
CUDA_VISIBLE_DEVICES=1 bash policy/pi/inference.sh
```

To specify the checkpoint directly, run the equivalent Python command from the repository root.

```bash
CUDA_VISIBLE_DEVICES=1 python policy/pi/agent_policy/server_hint_piper.py \
  --config pi05_piper_spell_HINT --checkpoint-dir /path/to/saved/step \
  --host 127.0.0.1 --port 8001
```

The launcher binds to `127.0.0.1:8001`. For separate hosts, change its `--host` to a reachable private address and set `deploy.policy_url` in the Agent YAML to `ws://<policy-host>:8001`.

**2. Agent on GPU 0.** For the Fast VLM example, set the Qwen3-VL-2B, Qwen3-VL-8B, GroundingDINO and SAM 2 paths in the online preset. For a [trained router](agent.md#fast-router), use its inference preset and checkpoint instead of the Fast VLM weights. [serve_agent.sh](../scripts/serve_agent.sh) runs [python -m hint.serving](../src/hint/serving/__main__.py). The default bind address is `0.0.0.0:8000`.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_agent.sh \
  --config configs/inference/local/letter_slow_qwen_fast_vlm_local.yaml \
  --host 0.0.0.0 --port 8000
```

### Piper deployment

The robot is the HTTP client. Send one synchronized observation at a time to [`POST /infer`](../src/hint/serving/api_server.py) on the Agent host (default port `8000`). Each request belongs to the current episode until the robot sends a reset.

#### Observation format

Use `multipart/form-data` with the following fields.

| Field | Type | When to send | Contents |
| --- | --- | --- | --- |
| `global_image` | Image file | Every request | Raw global view |
| `left_wrist_image` | Image file | Every request | Raw left wrist view |
| `right_wrist_image` | Image file | Every request | Raw right wrist view |
| `low_dim_window` | JSON array encoded as text | Every request | Oldest to newest, synchronized with the images. Use 12 × 28 finite numbers for Piper. |
| `reset` | Boolean | First request of each episode | Set to `true` to initialize the episode. Defaults to `false`. |
| `prompt` | Text | Required with `reset=true` | Full episode goal. Start a new episode when the goal changes. |

Keep the history at 30 Hz even when requesting actions at 3 Hz. Each row contains 14 state values followed by 14 effort values in the same order. State order is six left joint angles (rad), left jaw width (m), six right joint angles and right jaw width. The latest row supplies the current state. The endpoint also accepts state-only rows of width 14.

#### Response format

The Agent returns JSON. Optional fields can be absent.

| Field | Type | How the robot uses it |
| --- | --- | --- |
| `episode_id`, `route_version` | String, integer | Discard queued actions when either changes. |
| `policy_ready`, `stale` | Booleans | Accept a chunk only when `policy_ready=true` and `stale=false`. |
| `actions` | Optional N × 14 array | Each row contains absolute joint and jaw targets in state order and units. |
| `instruction`, `cameras` | String, list of strings | Current subtask and active views, when available. |
| `task_status` | Optional string | Episode status when reported (`active`, `reviewing`, `blocked` or `completed`). |

On an error, a stale response or a missing or empty chunk, hold execution. Request a fresh observation before resuming an active episode.

### Agent to policy contract

The [Agent client](../src/hint/serving/policy.py) checks the server's initial `model_type=hint_policy` metadata. For each ready observation it packs the following fields with `openpi_client.msgpack_numpy`.

- `observation/global`, `observation/left_wrist`, `observation/right_wrist` are policy-ready 224 × 224 × 3 RGB arrays (`uint8`).
- `observation/state` is the latest 14-element `float32` vector.
- `prompt` is the active instruction or the episode goal according to the preset. `semantic_grounding` carries per-camera attention data.

The policy replies with `actions` of shape `N × 14`. The Agent checks shape, finite values and route freshness before forwarding actions. A policy connection or inference error returns HTTP 502 to the robot.
