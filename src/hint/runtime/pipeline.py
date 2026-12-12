"""Online stage-aware multi-camera grounding and rendering runtime."""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from hint.core.config_loader import DEFAULT_CONFIG_PATH, load_reasoning_config
from hint.core.runtime_options import (
    SEMANTIC_INTENT_ATTENTION,
    SEMANTIC_INTENT_NONE,
    injects_attention,
    injects_highlighting,
    semantic_intent_injection,
    skipped_stages,
)
from hint.interface.highlighting import MaskRenderConfig, render_mask_overlay
from hint.runtime.frame_pipeline import get_current_frame_index, prepare_frame, run_frame_pipeline
from hint.runtime.render_img_output import save_render_images
from hint.runtime.session_state import get_task_state
from hint.tools.profiling import PROFILER
from hint.tasks.operations import current_visual_target, resolve_policy_instruction
from hint.interface.attention import (
    resolve_model_input_resolution,
    resolve_output_resolution,
    zero_attention_payload,
)
from hint.agents.fast.monitor.types import StagePredictor
from hint.agents.fast.router.runtime.manipulation_pattern_router import ManipulationPatternRouter
from hint.agents.fast.router.runtime.source import AnnotationStageSource, PredictStageSource, build_stage_source
from hint.core.routing import (
    ALL_CAMERAS,
    GLOBAL_CAMERA,
    CameraName,
    MultiCameraFrame,
    StageClassifierOutput,
    StageDecision,
)
from hint.agents.fast.completion import pass_subtask_to_policy
from hint.tasks import SubtaskManager, build_subtask_manager
from hint.agents.fast.tracking import TrackingManager
from hint.agents.fast.tracking.state import global_render_mode
from hint.agents.slow.agent import SlowAgent
from hint.agents.fast.agent import FastAgent
from hint.core.contracts import Event
from hint.runtime.session_state import commit_intent, commit_grounding, commit_proposal, session_identity

_logger = logging.getLogger(__name__)


def _steering_attention(
    mode: str,
    *,
    model_input_resolution: tuple[int, int],
    images: dict[Any, Image.Image] | None = None,
    active_cameras: tuple[Any, ...] = (),
    tracker_manager: Any | None = None,
) -> dict[Any, dict[str, Any] | None]:
    """Attention payload for the policy. ``none`` is an all-zero matrix."""
    if mode == SEMANTIC_INTENT_NONE:
        payload = zero_attention_payload(model_input_resolution)
        return {camera: payload for camera in ALL_CAMERAS}
    if injects_attention(mode) and tracker_manager is not None and images is not None:
        return tracker_manager.current_semantic_grounding(
            images=images,
            active_cameras=active_cameras,
            model_input_resolution=model_input_resolution,
        )
    return {camera: None for camera in ALL_CAMERAS}


@dataclass
class StageAwareStepResult:
    rendered_images: dict[CameraName, Image.Image]
    decision: StageDecision
    prompt: str
    instruction: str
    tracker_valid: dict[CameraName, bool]
    semantic_grounding: dict[CameraName, dict[str, Any] | None]
    frame_idx: int
    metadata: dict[str, Any] = field(default_factory=dict)
    output_cameras: tuple[CameraName, ...] | None = None


@dataclass
class PatternUpdate:
    """Pattern, routing and subtask state after one classifier step.

    Tracking and slow grounding are not part of this update. ``/step`` applies
    them afterwards; the split endpoints apply them on their own frames.
    """

    decision: StageDecision
    event: Event
    prompt: str
    instruction: str
    subtask_advanced: bool
    needs_reasoning: bool
    output_cameras: tuple[CameraName, ...]
    stage_skipped: bool
    metadata: dict[str, Any]
    frame_idx: int
    epoch: int
    defer_grounding: bool = False


@dataclass
class _FramePrep:
    images: dict[CameraName, Image.Image]
    robot_state: Any
    task_state: Any
    frame_idx: int
    semantic_intent_mode: str
    model_input_resolution: tuple[int, int]
    output_resolution: tuple[int, int]
    rule_render: Image.Image | None


@dataclass
class _Runtime:
    config_path: Path | None = None
    config_mtime: float | None = None
    config: dict[str, Any] = field(default_factory=dict)
    router: ManipulationPatternRouter | None = None
    tracker_manager: TrackingManager | None = None
    render_config: MaskRenderConfig | None = None
    stage_source: AnnotationStageSource | PredictStageSource | None = None
    stage_predictor: StagePredictor | None = None
    subtask_manager: SubtaskManager | None = None
    last_task_state_id: int | None = None
    slow_agent: SlowAgent | None = None
    fast_agent: FastAgent | None = None
    intent_override: Any = None
    epoch: int = 0
    last_pattern: PatternUpdate | None = None

    def ensure_loaded(self, config_path: str | Path | None = None) -> None:
        resolved_path = Path(config_path or os.getenv("REASONING_AGENT_CONFIG", DEFAULT_CONFIG_PATH))
        mtime = resolved_path.stat().st_mtime if resolved_path.exists() else None
        if self.config and self.config_path == resolved_path and self.config_mtime == mtime:
            return
        self.config = load_reasoning_config(resolved_path)
        self.slow_agent = SlowAgent(self.config)
        self.fast_agent = FastAgent(self.config)
        self.router = self.fast_agent.router
        self.tracker_manager = self.fast_agent.intent_manager.tracking
        self.render_config = MaskRenderConfig.from_config(self.config)
        self.stage_source = build_stage_source(self.config) if self.router is not None else None
        # In predict mode with a configured checkpoint, the runtime classifies the
        # incoming frame itself (no externally supplied stage required).
        self.stage_predictor = self.fast_agent.predictor
        self.subtask_manager = build_subtask_manager(self.config)
        self.config_path = resolved_path
        self.config_mtime = mtime
        self.last_task_state_id = None

    def reset_for_task_if_needed(self, task_state: Any) -> None:
        task_state_id = id(task_state) if task_state is not None else None
        if self.last_task_state_id == task_state_id:
            return
        if self.slow_agent is not None:
            self.slow_agent.reset()
        if self.fast_agent is not None:
            self.fast_agent.reset()
        if self.subtask_manager is not None:
            self.subtask_manager.reset()
        self.last_task_state_id = task_state_id
        self.intent_override = None
        self.epoch = 0
        self.last_pattern = None


_runtime = _Runtime()


def get_runtime() -> _Runtime:
    return _runtime


def reset_stage_aware_runtime() -> None:
    global _runtime
    _runtime = _Runtime()


def run_pattern_update(
    *,
    frames: MultiCameraFrame,
    robot_state: Any,
    stage_payload: Any = None,
    stage_id: int | None = None,
    low_dim: Any = None,
    low_dim_window: Any = None,
    task_instruction: str | None = None,
    model_input_resolution: tuple[int, int] | None = None,
    config_path: str | Path | None = None,
) -> PatternUpdate | StageAwareStepResult:
    """Background pattern step: classify, route and schedule. No tracking."""
    from hint.runtime.frame_flow import run_pattern_update as _run

    return _run(
        _runtime,
        frames=frames,
        robot_state=robot_state,
        stage_payload=stage_payload,
        stage_id=stage_id,
        low_dim=low_dim,
        low_dim_window=low_dim_window,
        task_instruction=task_instruction,
        model_input_resolution=model_input_resolution,
        config_path=config_path,
    )


def run_reasoning_update(
    *,
    frames: MultiCameraFrame,
    robot_state: Any,
) -> PatternUpdate:
    """Slow grounding for the pattern already committed by ``run_pattern_update``."""
    from hint.runtime.frame_flow import run_reasoning_update as _run

    return _run(_runtime, frames=frames, robot_state=robot_state)


def run_render_update(
    *,
    frames: MultiCameraFrame,
    robot_state: Any,
    model_input_resolution: tuple[int, int] | None = None,
    config_path: str | Path | None = None,
) -> StageAwareStepResult:
    """SAM2 propagation plus highlight and attention for the current pattern."""
    from hint.runtime.frame_flow import run_render_update as _run

    return _run(
        _runtime,
        frames=frames,
        robot_state=robot_state,
        model_input_resolution=model_input_resolution,
        config_path=config_path,
    )


def run_stage_aware_frame_pipeline(
    *,
    frames: MultiCameraFrame,
    robot_state: Any,
    stage_payload: Any = None,
    stage_id: int | None = None,
    low_dim: Any = None,
    low_dim_window: Any = None,
    task_instruction: str | None = None,
    model_input_resolution: tuple[int, int] | None = None,
    config_path: str | Path | None = None,
) -> StageAwareStepResult:
    """Pattern, then track-and-ground, then render, all on this one frame."""
    from hint.runtime.frame_flow import run_step

    return run_step(
        _runtime,
        frames=frames,
        robot_state=robot_state,
        stage_payload=stage_payload,
        stage_id=stage_id,
        low_dim=low_dim,
        low_dim_window=low_dim_window,
        task_instruction=task_instruction,
        model_input_resolution=model_input_resolution,
        config_path=config_path,
    )



def render_stage_images(
    *,
    images: dict[CameraName, Image.Image],
    active_cameras: tuple[CameraName, ...],
    tracker_manager: TrackingManager,
    render_config: MaskRenderConfig,
    render_enabled: bool,
    dropout_probability: float,
) -> dict[CameraName, Image.Image]:
    if not render_enabled:
        return dict(images)

    use_dropout = dropout_probability > 0.0 and random.random() < dropout_probability
    if use_dropout:
        return dict(images)

    rendered: dict[CameraName, Image.Image] = dict(images)
    for camera in active_cameras:
        image = images.get(camera)
        if image is None:
            continue
        mask = tracker_manager.valid_mask(camera)
        if mask is None:
            continue
        rendered[camera] = render_mask_overlay(image, mask, render_config)
    return rendered


def _save_stage_outputs(
    rendered: dict[CameraName, Image.Image],
    frame_idx: int,
    *,
    stage: str | None = None,
    prompt: str | None = None,
) -> None:
    save_render_images(rendered, frame_idx, stage=stage, prompt=prompt)
