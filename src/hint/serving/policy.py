"""Forward the committed HINT observation to the Piper policy over MessagePack."""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np

from hint.core.routing import ALL_CAMERAS
from hint.interface.attention import resize_policy_image


class PiperPolicy:
    """One synchronous WebSocket for the agent's ordered inference requests."""

    def __init__(self):
        self.connection = ExitStack()
        self.socket = None
        self.url = None

    def close(self):
        self.socket = None
        self.connection.close()

    def infer(self, url: str, result, state: list[float], prompt: str) -> list[list[float]]:
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        observation = {
            f"observation/{name}": np.asarray(resize_policy_image(result.rendered_images[name]))
            for name in ALL_CAMERAS
        }
        observation.update({
            "observation/state": np.asarray(state, dtype=np.float32),
            "prompt": prompt,
            "semantic_grounding": result.semantic_grounding,
        })
        try:
            if self.socket is None or self.url != url:
                self.close()
                self.url = url
                self.socket = self.connection.enter_context(
                    connect(url, compression=None, open_timeout=5, close_timeout=1)
                )
                metadata = msgpack_numpy.unpackb(self.socket.recv(timeout=5))
                if metadata.get("model_type") != "hint_policy":
                    raise ValueError("Expected server_hint_piper.py")
            self.socket.send(msgpack_numpy.packb(observation))
            reply = self.socket.recv(timeout=10)
            if isinstance(reply, str):
                raise ValueError(reply)
            actions = np.asarray(msgpack_numpy.unpackb(reply)["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[1] != 14 or not np.isfinite(actions).all():
                raise ValueError("Expected finite Piper actions with shape (N, 14)")
            return actions.tolist()
        except Exception:
            # Never replay a failed request against a newer observation.
            self.close()
            raise
