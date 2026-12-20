"""Validate observations and advance the episode only for /monitor, /step and /infer."""
from __future__ import annotations

from typing import Any

from hint.agents.fast.tracking.state import global_render_mode
from hint.core.routing import MultiCameraFrame
from hint.core.runtime_options import injects_highlighting, semantic_intent_injection
from hint.interface.attention import resolve_model_input_resolution, resolve_output_resolution
from hint.runtime.frame_pipeline import get_current_frame_index, prepare_frame, run_frame_pipeline
from hint.runtime.monitoring import strategy
from hint.runtime.policy_view import task_loop
from hint.runtime.session_state import get_task_state, session_identity
from hint.tools.profiling import PROFILER


def _require(runtime: Any) -> None:
    if (
        runtime.tracker_manager is None
        or runtime.render_config is None
        or runtime.subtask_manager is None
        or runtime.slow_agent is None
        or runtime.fast_agent is None
        or (runtime.router is None and runtime.fast_agent.monitor is None)
        or (runtime.router is not None and runtime.stage_source is None)
    ):
        raise RuntimeError("stage-aware runtime failed to initialize")


def prepare_frame_inputs(
    runtime: Any,
    *,
    frames: MultiCameraFrame,
    robot_state: Any,
    model_input_resolution: tuple[int, int] | None,
    config_path: str | Any,
    advance_frame: bool,
) -> Any:
    """Load the runtime and the frame. May return an early task-complete step."""
    from hint.runtime.pipeline import StageAwareStepResult, _FramePrep, _steering_attention

    if advance_frame:
        runtime.ensure_loaded(config_path)
    _require(runtime)
    images = {
        camera: frames.images[camera].convert("RGB")
        for camera in frames.available_cameras()
    }
    if "global" not in images:
        raise ValueError("stage-aware pipeline requires a global camera image")

    task_state = get_task_state()
    if task_state is None:
        raise RuntimeError("task_state is not initialized; call reset.run_reset_pipeline first")
    if advance_frame:
        runtime.reset_for_task_if_needed(task_state)
    semantic_intent_mode = semantic_intent_injection(runtime.config)
    resolved_model_input_resolution = resolve_model_input_resolution(
        runtime.config,
        model_input_resolution,
    )
    resolved_output_resolution = resolve_output_resolution(runtime.config)
    prep = _FramePrep(
        images=images, robot_state=robot_state, task_state=task_state,
        frame_idx=0, semantic_intent_mode=semantic_intent_mode,
        model_input_resolution=resolved_model_input_resolution,
        output_resolution=resolved_output_resolution, rule_render=None,
    )
    if not advance_frame:
        prep.frame_idx = get_current_frame_index()
        return prep

    needs_rule_render = (
        injects_highlighting(semantic_intent_mode)
        and global_render_mode(runtime.config) != "block_mask"
    )
    if needs_rule_render:
        prep.rule_render = run_frame_pipeline(images["global"], robot_state, save_debug=False)
        prep.frame_idx = get_current_frame_index()
        return prep

    prep.frame_idx, task_complete = prepare_frame(task_state)
    if not task_complete or task_loop(runtime):
        return prep

    completed_decision = strategy(runtime).completed_decision(runtime)
    PROFILER.set_stage(completed_decision.confirmed_stage, completed_decision.stage_id)
    episode_id, version = session_identity()
    return StageAwareStepResult(
        rendered_images=dict(images),
        decision=completed_decision,
        prompt="",
        instruction="",
        tracker_valid=(runtime.tracking_plan or runtime.tracker_manager).valid_flags(),
        semantic_grounding=_steering_attention(
            semantic_intent_mode,
            model_input_resolution=resolved_model_input_resolution,
        ),
        frame_idx=prep.frame_idx,
        metadata={
            "fallback": "task_complete",
            "episode_id": episode_id, "intent_version": version, "epoch": runtime.epoch,
            "semantic_intent_injection": semantic_intent_mode,
            "model_input_resolution": list(resolved_model_input_resolution),
            "output_resolution": list(resolved_output_resolution),
        },
    )
