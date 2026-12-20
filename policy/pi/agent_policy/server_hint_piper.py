"""Piper policy receiver for HINT /infer and split deployment clients.

Request (unbatched):
  observation/{global,left_wrist,right_wrist}: uint8 RGB arrays, (H, W, 3)
  observation/state: float32 array, (14,), left6 + gripper + right6 + gripper
  prompt: nonempty string; semantic_grounding: HINT attention payload dict
Response: {"actions": float32 array, (N, 14)} in absolute joint/width units.

HINT supplies rendered, policy-sized views and selects the policy prompt.
Raw camera frames and sensor history are inputs to the agent.
"""

from __future__ import annotations

import dataclasses
from functools import partial
import os
import sys
import threading
import time
import traceback

import numpy as np
import tyro
import websockets.exceptions
import websockets.sync.server

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (os.path.join(_root, "src"), _root):
    if path not in sys.path:
        sys.path.insert(0, path)

from openpi.policies import policy_config as _policy_config
from openpi.training import config as _train_config
from openpi_client import msgpack_numpy


IMAGE_KEYS = tuple(f"observation/{camera}" for camera in ("global", "left_wrist", "right_wrist"))
IMAGE_SHAPE = (224, 224, 3)


def _policy_observation(obs: dict) -> dict:
    """Pass the deploy observation through. Shape and dtype are the caller's choice."""
    return {
        **{key: obs[key] for key in IMAGE_KEYS},
        "observation/state": obs["observation/state"],
        "prompt": obs["prompt"],
        "semantic_grounding": obs["semantic_grounding"],
    }


def _policy_actions(result: dict) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(result["actions"], dtype=np.float32))


def handle_connection(ws, *, policy, metadata: dict, infer_lock: threading.Lock) -> None:
    client = ws.remote_address
    print(f"[CONNECT] {client}", flush=True)
    packer = msgpack_numpy.Packer()
    ws.send(packer.pack(metadata))
    frame_count = 0
    try:
        while True:
            request = msgpack_numpy.unpackb(ws.recv())
            if request.get("policy_ready") is False:
                ws.send(packer.pack(dict(actions=np.empty((0, 14), dtype=np.float32),
                                         policy_ready=False, task_status=request.get("task_status"))))
                continue
            obs = _policy_observation(request)
            frame_count += 1
            print(f"  [frame={frame_count}] instruction={obs['prompt']!r}", flush=True)
            with infer_lock:
                t_infer = time.time()
                result = policy.infer(obs)
                dt = time.time() - t_infer
            actions = _policy_actions(result)
            print(f"  infer: {dt * 1000:.0f}ms  actions={actions.shape}", flush=True)
            ws.send(packer.pack({"actions": actions}))
    except websockets.exceptions.ConnectionClosed:
        pass
    except Exception as exc:
        traceback.print_exc()
        # The OpenPI client treats text frames as server errors.
        try:
            ws.send(str(exc))
        except websockets.exceptions.ConnectionClosed:
            pass
    finally:
        print(f"[DISCONNECT] {client}  frames={frame_count}", flush=True)


@dataclasses.dataclass
class Args:
    config: str = ""
    """Training config name."""
    checkpoint_dir: str = ""
    """Path to checkpoint directory."""
    port: int = 8001
    host: str = "0.0.0.0"


def main(args: Args):
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(var, None)
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")

    print(f"[1/2] Loading policy: {args.config} ...", flush=True)
    t0 = time.time()
    cfg = _train_config.get_config(args.config)
    policy = _policy_config.create_trained_policy(cfg, args.checkpoint_dir)
    print(f"[2/2] Model loaded ({time.time() - t0:.1f}s).", flush=True)

    print("  Warming up …", flush=True)
    t0 = time.time()
    policy.infer({
        **{key: np.zeros(IMAGE_SHAPE, dtype=np.uint8) for key in IMAGE_KEYS},
        "observation/state": np.zeros(14, dtype=np.float32),
        "prompt": "pick up the object",
        "semantic_grounding": {},
    })
    print(f"  Warmup done ({time.time() - t0:.1f}s)", flush=True)

    metadata = {
        "model_type": "hint_policy",
        "state_dim": 14,
        "action_dim": 14,
        "action_horizon": cfg.model.action_horizon,
        "attention_injection": cfg.model.attention_injection,
    }
    handler = partial(handle_connection, policy=policy, metadata=metadata, infer_lock=threading.Lock())
    print(f"\nHINT POLICY SERVER READY — ws://{args.host}:{args.port}", flush=True)
    print(f"  config: {args.config}; RGB: 224x224; actions: full (N, 14) chunk", flush=True)
    server = websockets.sync.server.serve(
        handler, args.host, args.port,
        max_size=None, ping_timeout=120, ping_interval=30,
    )
    server.serve_forever()


if __name__ == "__main__":
    main(tyro.cli(Args))
