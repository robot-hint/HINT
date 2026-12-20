"""Propagate tracking, then paint and export an accepted snapshot."""
from __future__ import annotations

from typing import Any

from hint.agents.fast.tracking.state import global_render_mode
from hint.core.routing import GLOBAL_CAMERA
from hint.core.runtime_options import SEMANTIC_INTENT_ATTENTION, injects_highlighting
from hint.runtime.inference_context import tracking_inference
from hint.runtime.grounding.joint import restore_destination
from hint.runtime.session_state import commit_grounding
from hint.tools.profiling import PROFILER


def propagate(runtime, prep, update):
    with tracking_inference(synchronize=True):
        tracker = runtime.tracker_manager
        tracker.update_existing(prep.images, active_cameras=update.output_cameras)
        if update.local_tracking_only:
            restore_destination(runtime, update, prep.images, prep.task_state)
        for camera in update.output_cameras:
            state = tracker.states[camera]
            if not state.valid and state.metadata.get("gripper_open") and camera in prep.images:
                tracker.ground_camera(
                    camera=camera, image=prep.images[camera], prompt=update.prompt,
                    frame_idx=update.frame_idx, stage_name=update.decision.confirmed_stage,
                    task_state=prep.task_state, seed_only=True,
                )


def stale_result(prep, update, sam_ms):
    from hint.runtime.pipeline import StageAwareStepResult
    return StageAwareStepResult(
        rendered_images={}, decision=update.decision, prompt=update.prompt,
        instruction=update.instruction, tracker_valid={}, semantic_grounding={},
        frame_idx=prep.frame_idx, output_cameras=update.output_cameras,
        metadata=dict(update.metadata, stale=True, policy_ready=False,
                      timing_ms={"sam2": sam_ms, "paint": 0.0}),
    )


def render_step(runtime: Any, prep: Any, update: Any) -> Any:
    from hint.runtime.pipeline import StageAwareStepResult, _save_stage_outputs, _steering_attention, render_stage_images

    images = prep.images
    decision = update.decision
    episode_id = update.metadata.get("episode_id")
    intent_version = update.metadata.get("intent_version")
    snapshot = runtime.fast_agent.intent_manager.snapshot(
        episode_id=episode_id,
        intent_version=intent_version,
        frame_id=prep.frame_idx,
        cameras=update.output_cameras,
    )
    with runtime.decision_lock:
        if update.metadata["route_version"] == runtime.route_version:
            commit_grounding(snapshot)
    render_cfg = runtime.config["render"]
    policy_render_enabled = injects_highlighting(prep.semantic_intent_mode) and bool(
        render_cfg["enabled"]
    )
    with PROFILER.section("render"):
        rendered = render_stage_images(
            images=images,
            active_cameras=update.output_cameras,
            tracker_manager=runtime.tracker_manager,
            render_config=runtime.render_config,
            render_enabled=policy_render_enabled,
            dropout_probability=float(render_cfg.get("dropout_probability", 0.0)),
        )
    if (
        injects_highlighting(prep.semantic_intent_mode)
        and global_render_mode(runtime.config) != "block_mask"
    ):
        rendered[GLOBAL_CAMERA] = prep.rule_render
    if update.metadata.get("raw_subtask"):
        rendered = images
    debug_images = rendered
    if prep.semantic_intent_mode == SEMANTIC_INTENT_ATTENTION and bool(
        render_cfg.get("debug_overlay", False)
    ):
        debug_images = render_stage_images(
            images=images,
            active_cameras=update.output_cameras,
            tracker_manager=runtime.tracker_manager,
            render_config=runtime.render_config,
            render_enabled=True,
            dropout_probability=0.0,
        )
    _save_stage_outputs(
        debug_images,
        prep.frame_idx,
        stage=decision.confirmed_stage if decision.stage_id else update.instruction,
        prompt=update.prompt,
    )
    semantic_grounding = _steering_attention(
        prep.semantic_intent_mode,
        model_input_resolution=prep.model_input_resolution,
        images=images,
        active_cameras=update.output_cameras,
        tracker_manager=runtime.tracker_manager,
    )
    return StageAwareStepResult(
        rendered_images=rendered,
        output_cameras=update.output_cameras,
        decision=decision,
        prompt=update.prompt,
        instruction=update.instruction,
        tracker_valid=runtime.tracker_manager.valid_flags(),
        semantic_grounding=semantic_grounding,
        frame_idx=prep.frame_idx,
        metadata={
            "fallback": None,
            "semantic_intent_injection": prep.semantic_intent_mode,
            "semantic_intent_stage_skipped": update.stage_skipped,
            "model_input_resolution": list(prep.model_input_resolution),
            "output_resolution": list(prep.output_resolution),
            **update.metadata,
        },
    )
