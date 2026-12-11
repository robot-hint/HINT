"""Policy websocket server for the split HINT deploy.

The robot client already talks to HINT. This process only receives the
highlighted images, attention maps, joint state and instruction, then returns
the raw action chunk.
"""

from __future__ import annotations

import base64
import dataclasses
import os
import sys
import threading
import time
import traceback
from typing import Optional

import cv2
import numpy as np
from PIL import Image
import websockets.exceptions
import websockets.sync.server

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_scripts_dir = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(_root, "src"), _root, _scripts_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

from openpi_client import msgpack_numpy
from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _train_config


def _squeeze_obs_for_policy(obs: dict) -> dict:
    """Drop a leading batch dim of 1, matching the OpenPI websocket server."""
    def squeeze_first_dim(value):
        if isinstance(value, dict):
            return {k: squeeze_first_dim(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(squeeze_first_dim(v) for v in value)
        if hasattr(value, "shape") and len(value.shape) > 0 and value.shape[0] == 1:
            return value.squeeze(0)
        return value

    obs = squeeze_first_dim(obs)
    if "observation/state" in obs:
        st = obs["observation/state"]
        if isinstance(st, np.ndarray) and st.ndim > 0 and st.shape[0] == 1:
            obs["observation/state"] = st.squeeze(0)
    return obs


def _decode_image(raw) -> np.ndarray:
    """Decode base64, raw bytes, numpy, or msgpack-numpy dict to uint8 HWC RGB."""
    if isinstance(raw, dict):
        if "data" in raw and "shape" in raw:
            dtype = np.dtype(raw.get("type", "uint8"))
            arr = np.frombuffer(raw["data"], dtype=dtype).reshape(raw["shape"]).copy()
            return _decode_image(arr)
        return np.zeros((480, 640, 3), dtype=np.uint8)
    if isinstance(raw, list):
        raw = np.asarray(raw, dtype=np.uint8)
    if isinstance(raw, str):
        raw = base64.b64decode(raw)
    if isinstance(raw, np.ndarray) and raw.ndim >= 2:
        img = raw.astype(np.uint8) if raw.dtype != np.uint8 else raw
        if img.ndim == 3 and img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        return img
    buf = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else np.zeros((480, 640, 3), dtype=np.uint8)


POLICY_IMAGE_H, POLICY_IMAGE_W = _model.IMAGE_RESOLUTION  # (224, 224)


def _resize_hwc(image: np.ndarray, width: int, height: int) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[:2] == (height, width):
        return arr
    return np.asarray(Image.fromarray(arr).resize((width, height)))


def _policy_rgb(raw) -> np.ndarray:
    """Highlighted frame from the deploy client, resized to the policy input."""
    if raw is None:
        return np.zeros((POLICY_IMAGE_H, POLICY_IMAGE_W, 3), dtype=np.uint8)
    return _resize_hwc(_decode_image(raw), POLICY_IMAGE_W, POLICY_IMAGE_H)


_CAM_MAP = {
    "camera_front": "observation/global",
    "camera_left": "observation/left_wrist",
    "camera_right": "observation/right_wrist",
}


def _client_prompt(obs: dict, default_prompt: str = "") -> str:
    """Read instruction / prompt / task from the observation."""
    sd = obs.get("state", obs)
    if not isinstance(sd, dict):
        sd = {}
    for key in ("instruction", "prompt", "task"):
        val = obs.get(key)
        if val is None:
            val = sd.get(key)
        if val is None:
            continue
        if isinstance(val, np.ndarray):
            val = val.flat[0] if val.size else ""
        if isinstance(val, (list, tuple)):
            val = val[0] if val else ""
        text = str(val).strip()
        if text and text != "None":
            return text
    return str(default_prompt or "").strip()


def _decode_array(raw) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        return np.asarray(raw, dtype=np.float32).reshape(-1)
    if isinstance(raw, dict) and "data" in raw and "shape" in raw:
        dtype = np.dtype(raw.get("type", "float32"))
        return np.frombuffer(raw["data"], dtype=dtype).reshape(raw["shape"]).copy()
    return np.asarray(raw, dtype=np.float32).reshape(-1)


def _extract_robot_state_14d(obs: dict) -> np.ndarray:
    raw_state = obs.get("observation/state")
    if raw_state is not None:
        state = _decode_array(raw_state).astype(np.float32).flatten()[:14]
        if len(state) < 14:
            state = np.pad(state, (0, 14 - len(state)))
        return state
    sd = obs.get("state", obs)
    if not isinstance(sd, dict):
        sd = {}
    f1 = np.array(sd.get("follow1_pos", [0.0] * 7), dtype=np.float32)[:7]
    f2 = np.array(sd.get("follow2_pos", [0.0] * 7), dtype=np.float32)[:7]
    return np.concatenate([f1, f2]).astype(np.float32)


def _is_openpi_native(obs: dict) -> bool:
    return "observation/global" in obs or "observation/state" in obs


def _policy_actions(result: dict) -> np.ndarray:
    actions = np.asarray(result["actions"], dtype=np.float32)
    if actions.ndim == 1:
        actions = actions.reshape(1, -1)
    if actions.shape[1] < 14:
        actions = np.pad(actions, ((0, 0), (0, 14 - actions.shape[1])))
    elif actions.shape[1] > 14:
        actions = actions[:, :14]
    return np.ascontiguousarray(actions)


def _openpi_observation(obs: dict, prompt: str) -> dict:
    state = _extract_robot_state_14d(obs)
    if _is_openpi_native(obs):
        images = {
            "observation/global": obs.get("observation/global"),
            "observation/left_wrist": obs.get("observation/left_wrist"),
            "observation/right_wrist": obs.get("observation/right_wrist"),
        }
    else:
        views = obs.get("views", obs)
        images = {
            openpi_key: views.get(client_key)
            for client_key, openpi_key in _CAM_MAP.items()
        }
    openpi_obs = {
        key: _policy_rgb(raw)
        for key, raw in images.items()
    }
    openpi_obs["observation/state"] = state
    openpi_obs["prompt"] = prompt
    return openpi_obs


@dataclasses.dataclass
class Args:
    config: str = ""
    """Training config name."""
    checkpoint_dir: str = ""
    """Path to checkpoint directory."""
    port: int = 8001
    host: str = "0.0.0.0"
    default_prompt: Optional[str] = ""
    """Fallback prompt when the client sends nothing."""
    device: str = "cuda"
    agent_prompt: str = "pick up the black block and place it on the board"
    """Fallback prompt when the observation has no instruction."""


def main(args: Args):
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                "all_proxy", "ALL_PROXY"):
        os.environ.pop(var, None)
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")

    print(f"[1/2] Loading policy: {args.config} ...", flush=True)
    t0 = time.time()
    cfg = _train_config.get_config(args.config)
    attention_enabled = bool(getattr(cfg.model, "attention_injection", False))
    policy = _policy_config.create_trained_policy(
        cfg, args.checkpoint_dir, default_prompt=args.default_prompt,
    )
    print(f"[2/2] Model loaded ({time.time() - t0:.1f}s).", flush=True)

    print("  Warming up …", flush=True)
    t0 = time.time()
    dummy = {
        "observation/state": np.zeros(14, dtype=np.float32),
        "observation/global": np.zeros((POLICY_IMAGE_H, POLICY_IMAGE_W, 3), dtype=np.uint8),
        "observation/left_wrist": np.zeros((POLICY_IMAGE_H, POLICY_IMAGE_W, 3), dtype=np.uint8),
        "observation/right_wrist": np.zeros((POLICY_IMAGE_H, POLICY_IMAGE_W, 3), dtype=np.uint8),
        "prompt": args.agent_prompt or args.default_prompt or "do the task",
    }
    if attention_enabled:
        dummy["semantic_grounding"] = {}
    try:
        policy.infer(dummy)
    except Exception:
        pass
    print(f"  Warmup done ({time.time() - t0:.1f}s)", flush=True)

    infer_lock = threading.Lock()
    metadata = {
        "model_type": "hint_policy",
        "state_dim": 14,
        "action_dim": 14,
        "action_horizon": cfg.model.action_horizon,
        "attention_injection": attention_enabled,
    }

    def handler(ws):
        client = ws.remote_address
        print(f"[CONNECT] {client}", flush=True)
        packer = msgpack_numpy.Packer()
        ws.send(packer.pack(metadata))
        frame_count = 0
        try:
            while True:
                raw = ws.recv()
                if isinstance(raw, str):
                    continue
                obs = _squeeze_obs_for_policy(msgpack_numpy.unpackb(raw))
                if obs.get("observation/global") is None and obs.get("views") is None:
                    continue
                frame_count += 1
                prompt = _client_prompt(obs, args.agent_prompt or args.default_prompt or "")
                openpi_obs = _openpi_observation(obs, prompt)
                if attention_enabled:
                    grounding = obs.get("semantic_grounding") or {}
                    if hasattr(grounding, "item"):
                        grounding = grounding.item()
                    openpi_obs["semantic_grounding"] = grounding
                print(f"  [frame={frame_count}] instruction={prompt!r}", flush=True)
                with infer_lock:
                    t_infer = time.time()
                    result = policy.infer(openpi_obs)
                    dt = time.time() - t_infer
                actions = _policy_actions(result)
                print(f"  infer: {dt * 1000:.0f}ms  actions={actions.shape}", flush=True)
                output = (
                    {"actions": actions}
                    if _is_openpi_native(obs)
                    else {
                        "follow1_pos": actions[:, :7].tolist(),
                        "follow2_pos": actions[:, 7:14].tolist(),
                    }
                )
                ws.send(packer.pack(output))
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as exc:
            print(f"  [ERROR] {exc}", flush=True)
            traceback.print_exc()
            try:
                ws.send(str(exc))
            except Exception:
                pass
        finally:
            print(f"[DISCONNECT] {client}  frames={frame_count}", flush=True)

    print(f"\nHINT POLICY SERVER READY — ws://{args.host}:{args.port}", flush=True)
    print(f"  config: {args.config}", flush=True)
    print(
        f"  policy_rgb_size: {POLICY_IMAGE_W}x{POLICY_IMAGE_H} "
        "(highlighted frames are supplied by the deploy client)",
        flush=True,
    )
    print("  actions: raw policy chunk", flush=True)
    print(flush=True)
    server = websockets.sync.server.serve(
        handler, args.host, args.port,
        max_size=None, ping_timeout=120, ping_interval=30,
    )
    server.serve_forever()


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
