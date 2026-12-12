"""One causal observation per update, shared by live inference and replay."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image

from hint.core.contracts import Event
from hint.core.routing import CameraName


@dataclass(frozen=True)
class MonitorInput:
    """Images and robot state are current. The sender samples the entire window.

    Rows are oldest first, with 14 states and optionally 14 efforts. Supply
    the latest window on every update, including rows shared with prior calls.
    """

    images: dict[CameraName, Image.Image]
    robot_state: Sequence[float] | np.ndarray
    low_dim_window: Sequence[Sequence[float]] | np.ndarray | None = None
    instruction: str = ""
    placing: bool = False
    tracking_valid: bool | None = None
    global_lost: bool = False
    wrist_lost: bool = False
    now: float | None = None  # monotonic seconds, supplied by replay
    # Optional state + effort vector. VLM only uses effort with use_force enabled.
    low_dim: Sequence[float] | np.ndarray | None = None
    active_target: str = ""
    stage_id: int | None = None


@dataclass(frozen=True)
class MonitorPrediction:
    """A stage proposal or a confirmed action observation, before plan advancement."""

    stage_id: int | None = None
    confidence: float | None = None
    progress: float | None = None
    progress_all: tuple[float, ...] = ()
    cameras: tuple[CameraName, ...] | None = None
    event: str = Event.CONTINUE.value
    progress_scope: Literal["stage", "subtask"] = "stage"
    open_wrist: CameraName | None = None
    visual_progress: float | None = None
    camera_scores: dict[str, float] = field(default_factory=dict)

    @property
    def camera(self) -> CameraName:
        if not self.cameras or len(self.cameras) != 1:
            raise ValueError("Expected one selected camera")
        return self.cameras[0]

    @property
    def complete(self) -> bool:
        return self.event == Event.SUBTASK_COMPLETED.value

    def to_payload(self) -> dict[str, Any]:
        payload = {}
        if self.stage_id is not None:
            payload["stage_id"] = self.stage_id
        if self.confidence is not None:
            payload["confidence"] = self.confidence
        if self.progress is not None:
            payload["progress"] = self.progress
        if self.progress_all:
            payload["progress_all"] = list(self.progress_all)
        if self.cameras is not None:
            payload["cameras"] = list(self.cameras)
        if self.cameras is not None or self.event != Event.CONTINUE.value:
            payload["event"] = self.event
        return payload


class Monitor(Protocol):
    def reset(self) -> None: ...

    def update(self, sample: MonitorInput) -> MonitorPrediction: ...


# Keep predict() for existing stage annotation and dataset export callers.
StagePrediction = MonitorPrediction


class StagePredictor(Monitor, Protocol):
    def predict(self, images: dict[CameraName, Image.Image], low_dim_vec: Any, *,
                low_dim_window: Any = None, instruction: str = "",
                active_target: str = "", stage_id: int | None = None) -> StagePrediction: ...

    def update(self, sample: MonitorInput) -> MonitorPrediction:
        return self.predict(
            sample.images, sample.robot_state if sample.low_dim is None else sample.low_dim,
            low_dim_window=sample.low_dim_window, instruction=sample.instruction,
            active_target=sample.active_target, stage_id=sample.stage_id,
        )
