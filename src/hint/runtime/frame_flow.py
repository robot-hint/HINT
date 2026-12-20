"""Orchestrate frame events. The split endpoints can run on different observations.

/monitor, /step and /infer advance the frame index. The server serializes tracker
ownership, while decision_lock protects monitor snapshots and their publication.
"""
from __future__ import annotations

import time
from typing import Any

from hint.agents.fast.tracking.manager import TrackingPlan
from hint.core.routing import MultiCameraFrame
from hint.runtime.frame_context import prepare_frame_inputs
from hint.runtime.grounding import independent, joint
from hint.runtime.inference_context import tracking_inference
from hint.runtime.monitoring import commit_monitor
from hint.runtime.rendering import propagate, render_step, stale_result
from hint.runtime.session_state import get_task_state

# Existing offline callers import these transition helpers from frame_flow.
from hint.runtime.grounding.recovery import note_reground_result as _note_reground_result  # noqa: F401
from hint.runtime.policy_view import apply_reground_cap as _apply_reground_cap  # noqa: F401
from hint.runtime.policy_view import refresh_reasoning as _refresh_reasoning  # noqa: F401


def _prepare(runtime, inputs):
    return prepare_frame_inputs(
        runtime, frames=inputs["frames"], robot_state=inputs["robot_state"],
        model_input_resolution=inputs.get("model_input_resolution"),
        config_path=inputs.get("config_path"), advance_frame=True,
    )


def _monitor(runtime, prep, inputs):
    return commit_monitor(
        runtime, prep, stage_payload=inputs.get("stage_payload"), stage_id=inputs.get("stage_id"),
        low_dim=inputs.get("low_dim"), low_dim_window=inputs.get("low_dim_window"),
        task_instruction=inputs.get("task_instruction"),
    )


def _apply_grounding(runtime, update, images, task_state, *, force=False):
    strategy = joint if runtime.slow_agent.joint else independent
    with tracking_inference():
        return strategy.apply(runtime, update, images, task_state, force=force)


def run_monitor_update(runtime: Any, **kwargs: Any) -> Any:
    from hint.runtime.pipeline import StageAwareStepResult

    prep = _prepare(runtime, kwargs)
    with runtime.decision_lock:
        if isinstance(prep, StageAwareStepResult):
            return runtime.machine.on_completed(prep)
        if runtime.tracking_plan is None:
            runtime.tracking_plan = TrackingPlan(runtime.tracker_manager)
    return _monitor(runtime, prep, kwargs)


def run_reasoning_update(runtime: Any, *, frames: MultiCameraFrame, robot_state: Any) -> Any:
    machine = runtime.machine
    update = machine.current("reason")
    # Only a new monitor observation releases the delay. An early /reason
    # must not use a pre-retreat image or consume a reground attempt.
    if update.defer_grounding and not runtime.slow_agent.joint:
        return update
    images = {camera: frames.images[camera].convert("RGB") for camera in frames.available_cameras()}
    runtime.consume_tracking_plan()
    update = _apply_grounding(runtime, update, images, get_task_state(), force=True)
    return machine.on_reason(update)


def run_render_update(
    runtime: Any,
    *,
    frames: MultiCameraFrame,
    robot_state: Any,
    model_input_resolution: tuple[int, int] | None = None,
    config_path: str | Any = None,
) -> Any:
    machine = runtime.machine
    with runtime.decision_lock:
        snapshot = machine.begin_render()
        prep = prepare_frame_inputs(
            runtime, frames=frames, robot_state=robot_state,
            model_input_resolution=model_input_resolution, config_path=config_path,
            advance_frame=False,
        )
        prep.frame_idx = snapshot.frame_idx

    started = time.perf_counter()
    propagate(runtime, prep, snapshot)
    sam_ms = (time.perf_counter() - started) * 1000
    with runtime.decision_lock:
        if not machine.on_tracking(snapshot):
            return stale_result(prep, snapshot, sam_ms)

    started = time.perf_counter()
    result = render_step(runtime, prep, snapshot)
    with runtime.decision_lock:
        if machine.stale(snapshot):
            result.metadata.update(stale=True, policy_ready=False)
    result.metadata["timing_ms"] = {"sam2": sam_ms, "paint": (time.perf_counter() - started) * 1000}
    return result


def run_step(runtime: Any, **kwargs: Any) -> Any:
    """Synchronous path: one observation, propagate before grounding, no forced retry."""
    from hint.runtime.pipeline import StageAwareStepResult

    runtime.consume_tracking_plan()
    prep = _prepare(runtime, kwargs)
    if isinstance(prep, StageAwareStepResult):
        return prep
    update = _monitor(runtime, prep, kwargs)
    update = _apply_grounding(runtime, update, prep.images, prep.task_state)
    runtime.stamp_route(update)
    return render_step(runtime, prep, update)
