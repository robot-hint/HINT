"""Split the stage-aware step into pattern, reasoning and render.

``/step`` still runs them on one frame, in the original order: classify and
route, propagate the current track, then re-ground when that decision asks for
it, then paint. The new endpoints run those pieces on different frames.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from PIL import Image

from hint.agents.fast.completion import pass_subtask_to_policy
from hint.core.contracts import Event
from hint.core.routing import (
    GLOBAL_CAMERA,
    CameraName,
    MultiCameraFrame,
    StageClassifierOutput,
)
from hint.core.runtime_options import (
    SEMANTIC_INTENT_ATTENTION,
    injects_highlighting,
    semantic_intent_injection,
    skipped_stages,
)
from hint.interface.attention import resolve_model_input_resolution, resolve_output_resolution
from hint.runtime.frame_pipeline import get_current_frame_index, prepare_frame, run_frame_pipeline
from hint.runtime.session_state import (
    commit_grounding,
    commit_intent,
    commit_proposal,
    get_task_state,
    session_identity,
)
from hint.agents.fast.router.runtime.predictor import StagePrediction
from hint.tasks.operations import current_visual_target, resolve_policy_instruction
from hint.tools.profiling import PROFILER
from hint.agents.fast.tracking.state import global_render_mode


def _require(runtime: Any) -> None:
    if (
        runtime.router is None
        or runtime.tracker_manager is None
        or runtime.render_config is None
        or runtime.stage_source is None
        or runtime.subtask_manager is None
        or runtime.slow_agent is None
        or runtime.fast_agent is None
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
    runtime.reset_for_task_if_needed(task_state)
    semantic_intent_mode = semantic_intent_injection(runtime.config)
    resolved_model_input_resolution = resolve_model_input_resolution(
        runtime.config,
        model_input_resolution,
    )
    resolved_output_resolution = resolve_output_resolution(runtime.config)
    rule_render = None
    if not advance_frame:
        return _FramePrep(
            images=images,
            robot_state=robot_state,
            task_state=task_state,
            frame_idx=get_current_frame_index(),
            semantic_intent_mode=semantic_intent_mode,
            model_input_resolution=resolved_model_input_resolution,
            output_resolution=resolved_output_resolution,
            rule_render=None,
        )

    needs_rule_render = (
        injects_highlighting(semantic_intent_mode)
        and global_render_mode(runtime.config) != "block_mask"
    )
    if needs_rule_render:
        rule_render = run_frame_pipeline(images["global"], robot_state, save_debug=False)
        frame_idx = get_current_frame_index()
    else:
        frame_idx, task_complete = prepare_frame(task_state)
        if task_complete:
            completed_decision = runtime.router.decide(
                StageClassifierOutput.from_payload(
                    None,
                    default_stage=runtime.router.registry.default_stage_name,
                    default_stage_id=runtime.router.registry.default_stage_id,
                )
            )
            PROFILER.set_stage(completed_decision.confirmed_stage, completed_decision.stage_id)
            return StageAwareStepResult(
                rendered_images=dict(images),
                decision=completed_decision,
                prompt="",
                instruction="",
                tracker_valid=runtime.tracker_manager.valid_flags(),
                semantic_grounding=_steering_attention(
                    semantic_intent_mode,
                    model_input_resolution=resolved_model_input_resolution,
                ),
                frame_idx=frame_idx,
                metadata={
                    "fallback": "task_complete",
                    "semantic_intent_injection": semantic_intent_mode,
                    "model_input_resolution": list(resolved_model_input_resolution),
                    "output_resolution": list(resolved_output_resolution),
                },
            )
    return _FramePrep(
        images=images,
        robot_state=robot_state,
        task_state=task_state,
        frame_idx=frame_idx,
        semantic_intent_mode=semantic_intent_mode,
        model_input_resolution=resolved_model_input_resolution,
        output_resolution=resolved_output_resolution,
        rule_render=rule_render,
    )


def commit_pattern(
    runtime: Any,
    prep: Any,
    *,
    stage_payload: Any = None,
    stage_id: int | None = None,
    low_dim: Any = None,
    low_dim_window: Any = None,
    task_instruction: str | None = None,
) -> Any:
    """Classify, stabilize, route and schedule the subtask. No SAM2 and no Qwen box."""
    from hint.runtime.pipeline import PatternUpdate

    images = prep.images
    task_state = prep.task_state
    default_stage = runtime.router.registry.default_stage_name
    default_stage_id = runtime.router.registry.default_stage_id
    prediction: StagePrediction | None = None
    if runtime.stage_predictor is not None and stage_id is None and stage_payload is None:
        active_stage = runtime.router.registry.get(
            runtime.router.stabilizer.confirmed_stage_id
        ).name
        prediction = runtime.stage_predictor.predict(
            images,
            prep.robot_state if low_dim is None else low_dim,
            low_dim_window=low_dim_window,
            instruction=resolve_policy_instruction(
                stage_name=active_stage, task_state=task_state, config=runtime.config
            ),
            active_target=str(current_visual_target(task_state, active_stage) or ""),
        )
        stage_id = prediction.stage_id
    predict_confidence = prediction.confidence if prediction is not None else None
    resolved_payload = runtime.stage_source.resolve_payload(
        stage_id=stage_id,
        external_payload=stage_payload,
    )
    if resolved_payload is None:
        resolved_payload = stage_payload
    if prediction is not None and isinstance(resolved_payload, dict):
        resolved_payload = {**resolved_payload, **prediction.to_payload()}
    stage_output = StageClassifierOutput.from_payload(
        resolved_payload,
        default_stage=default_stage,
        default_stage_id=default_stage_id,
    )
    monitoring = runtime.fast_agent.observe(stage_output)
    decision = monitoring.decision
    PROFILER.set_stage(decision.confirmed_stage, decision.stage_id)
    stage_skipped = decision.confirmed_stage in skipped_stages(runtime.config)
    output_cameras = () if stage_skipped else decision.route.cameras
    subtask_advanced = False
    if runtime.config.get("agents", {}).get("fast", {}).get("backend", "router") == "router":
        subtask_advanced = runtime.subtask_manager.observe(decision=decision, task_state=task_state)
    if subtask_advanced or decision.stage_changed:
        runtime.intent_override = None
    if monitoring.event in {Event.EXECUTION_FAILED, Event.SUBTASK_COMPLETED}:
        expected_episode, expected_version = session_identity()
        proposal = runtime.slow_agent.revise(
            images=images, task_state=task_state, event=monitoring.event
        )
        if commit_proposal(
            proposal, expected_episode=expected_episode, expected_version=expected_version
        ):
            runtime.intent_override = proposal
            runtime.slow_agent.reset()
            runtime.tracker_manager.reset()
    active_subtask = runtime.subtask_manager.current_subtask(task_state)
    prompt = runtime.slow_agent.target_phrase(
        decision=decision,
        images=images,
        task_state=task_state,
        task_instruction=task_instruction,
        event=Event.SUBTASK_COMPLETED if subtask_advanced else monitoring.event,
    )
    instruction = resolve_policy_instruction(
        stage_name=decision.confirmed_stage,
        task_state=task_state,
        config=runtime.config,
    )
    if runtime.intent_override is not None:
        prompt = runtime.intent_override.target
        instruction = runtime.intent_override.instruction
    intent = commit_intent(task_state, instruction=instruction, target=prompt)
    episode_id, _ = session_identity()
    if decision.stage_changed:
        runtime.epoch += 1
    runtime.tracker_manager.drop_unrouted_tracks(decision)
    needs_reasoning = runtime.tracker_manager.needs_reasoning(
        decision, prompt, subtask_advanced=subtask_advanced
    )
    confirmed_progress = decision.progress
    pattern = PatternUpdate(
        decision=decision,
        event=monitoring.event,
        prompt=prompt,
        instruction=instruction,
        subtask_advanced=subtask_advanced,
        needs_reasoning=needs_reasoning,
        output_cameras=tuple(output_cameras),
        stage_skipped=stage_skipped,
        frame_idx=prep.frame_idx,
        epoch=runtime.epoch,
        metadata={
            "episode_id": episode_id,
            "intent_version": intent.version,
            "event": monitoring.event.value,
            "subtask_advanced": subtask_advanced,
            "pass_instruction_to_policy": pass_subtask_to_policy(runtime.config),
            "active_subtask": active_subtask.description if active_subtask else None,
            "active_label": active_subtask.label if active_subtask else None,
            "active_target": (
                current_visual_target(task_state, decision.confirmed_stage)
                if task_state is not None
                else None
            ),
            "progress_idx": task_state.progress_idx if task_state is not None else None,
            "target_word": task_state.target_word if task_state is not None else None,
            "predicted_stage_id": stage_id if predict_confidence is not None else None,
            "predict_confidence": predict_confidence,
            "predict_progress": prediction.progress if prediction is not None else None,
            "confirmed_progress": confirmed_progress,
            "needs_reasoning": needs_reasoning,
            "epoch": runtime.epoch,
        },
    )
    runtime.last_pattern = pattern
    return pattern


def track_for_step(runtime: Any, prep: Any, pattern: Any) -> None:
    """Same order as before the split: propagate, then ground on this frame."""
    images = prep.images
    task_state = prep.task_state
    decision = pattern.decision
    target = (
        current_visual_target(task_state, decision.confirmed_stage) if task_state is not None else None
    )
    update = runtime.fast_agent.intent_manager.update
    kwargs = dict(
        active_cameras=pattern.output_cameras,
        frame_idx=prep.frame_idx,
        images=images,
        decision=decision,
        prompt=pattern.prompt,
        target_letter=target,
        task_state=task_state,
    )
    with torch.inference_mode():
        if torch.cuda.is_available():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                update(**kwargs)
        else:
            update(**kwargs)


def render_step(runtime: Any, prep: Any, pattern: Any) -> Any:
    from hint.runtime.pipeline import StageAwareStepResult, _save_stage_outputs, _steering_attention, render_stage_images

    images = prep.images
    decision = pattern.decision
    episode_id = pattern.metadata.get("episode_id")
    intent_version = pattern.metadata.get("intent_version")
    commit_grounding(
        runtime.fast_agent.intent_manager.snapshot(
            episode_id=episode_id,
            intent_version=intent_version,
            frame_id=prep.frame_idx,
            cameras=pattern.output_cameras,
        )
    )
    render_cfg = runtime.config["render"]
    policy_render_enabled = injects_highlighting(prep.semantic_intent_mode) and bool(
        render_cfg["enabled"]
    )
    with PROFILER.section("render"):
        rendered = render_stage_images(
            images=images,
            active_cameras=pattern.output_cameras,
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
    debug_images = rendered
    if prep.semantic_intent_mode == SEMANTIC_INTENT_ATTENTION and bool(
        render_cfg.get("debug_overlay", False)
    ):
        debug_images = render_stage_images(
            images=images,
            active_cameras=pattern.output_cameras,
            tracker_manager=runtime.tracker_manager,
            render_config=runtime.render_config,
            render_enabled=True,
            dropout_probability=0.0,
        )
    _save_stage_outputs(
        debug_images,
        prep.frame_idx,
        stage=decision.confirmed_stage,
        prompt=pattern.prompt,
    )
    semantic_grounding = _steering_attention(
        prep.semantic_intent_mode,
        model_input_resolution=prep.model_input_resolution,
        images=images,
        active_cameras=pattern.output_cameras,
        tracker_manager=runtime.tracker_manager,
    )
    return StageAwareStepResult(
        rendered_images=rendered,
        decision=decision,
        prompt=pattern.prompt,
        instruction=pattern.instruction,
        tracker_valid=runtime.tracker_manager.valid_flags(),
        semantic_grounding=semantic_grounding,
        frame_idx=prep.frame_idx,
        metadata={
            "fallback": None,
            "semantic_intent_injection": prep.semantic_intent_mode,
            "semantic_intent_stage_skipped": pattern.stage_skipped,
            "model_input_resolution": list(prep.model_input_resolution),
            "output_resolution": list(prep.output_resolution),
            **pattern.metadata,
        },
    )


def run_pattern_update(runtime: Any, **kwargs: Any) -> Any:
    from hint.runtime.pipeline import StageAwareStepResult

    prep = prepare_frame_inputs(
        runtime,
        frames=kwargs["frames"],
        robot_state=kwargs["robot_state"],
        model_input_resolution=kwargs.get("model_input_resolution"),
        config_path=kwargs.get("config_path"),
        advance_frame=True,
    )
    if isinstance(prep, StageAwareStepResult):
        return prep
    return commit_pattern(
        runtime,
        prep,
        stage_payload=kwargs.get("stage_payload"),
        stage_id=kwargs.get("stage_id"),
        low_dim=kwargs.get("low_dim"),
        low_dim_window=kwargs.get("low_dim_window"),
        task_instruction=kwargs.get("task_instruction"),
    )


def run_reasoning_update(runtime: Any, *, frames: MultiCameraFrame, robot_state: Any) -> Any:
    """Force a grounding pass for the pattern the background loop already committed."""
    pattern = runtime.last_pattern
    if pattern is None:
        raise RuntimeError("no pattern yet; call /pattern before /reason")
    images = {
        camera: frames.images[camera].convert("RGB")
        for camera in frames.available_cameras()
    }
    task_state = get_task_state()
    target = (
        current_visual_target(task_state, pattern.decision.confirmed_stage)
        if task_state is not None
        else None
    )
    kwargs = dict(
        frame_idx=pattern.frame_idx,
        images=images,
        decision=pattern.decision,
        prompt=pattern.prompt,
        target_letter=target,
        task_state=task_state,
        force=True,
    )
    with torch.inference_mode():
        if torch.cuda.is_available():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                runtime.tracker_manager.apply_stage_decision(**kwargs)
        else:
            runtime.tracker_manager.apply_stage_decision(**kwargs)
    runtime.epoch += 1
    pattern.needs_reasoning = runtime.tracker_manager.needs_reasoning(
        pattern.decision, pattern.prompt, subtask_advanced=False
    )
    pattern.epoch = runtime.epoch
    pattern.metadata["needs_reasoning"] = pattern.needs_reasoning
    pattern.metadata["epoch"] = runtime.epoch
    return pattern


def run_render_update(
    runtime: Any,
    *,
    frames: MultiCameraFrame,
    robot_state: Any,
    model_input_resolution: tuple[int, int] | None = None,
    config_path: str | Any = None,
) -> Any:
    """Propagate SAM2 on this frame and paint. Does not call the grounder."""
    pattern = runtime.last_pattern
    if pattern is None:
        raise RuntimeError("no pattern yet; call /pattern before /render")
    prep = prepare_frame_inputs(
        runtime,
        frames=frames,
        robot_state=robot_state,
        model_input_resolution=model_input_resolution,
        config_path=config_path,
        advance_frame=False,
    )
    t_sam = time.perf_counter()
    with torch.inference_mode():
        if torch.cuda.is_available():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                runtime.tracker_manager.update_existing(
                    prep.images, active_cameras=pattern.output_cameras
                )
            torch.cuda.synchronize()
        else:
            runtime.tracker_manager.update_existing(
                prep.images, active_cameras=pattern.output_cameras
            )
    sam_ms = (time.perf_counter() - t_sam) * 1000.0
    pattern.needs_reasoning = runtime.tracker_manager.needs_reasoning(
        pattern.decision, pattern.prompt, subtask_advanced=False
    )
    pattern.metadata["needs_reasoning"] = pattern.needs_reasoning
    t_paint = time.perf_counter()
    result = render_step(runtime, prep, pattern)
    result.metadata["timing_ms"] = {
        "sam2": sam_ms,
        "paint": (time.perf_counter() - t_paint) * 1000.0,
    }
    return result


def run_step(runtime: Any, **kwargs: Any) -> Any:
    from hint.runtime.pipeline import StageAwareStepResult

    prep = prepare_frame_inputs(
        runtime,
        frames=kwargs["frames"],
        robot_state=kwargs["robot_state"],
        model_input_resolution=kwargs.get("model_input_resolution"),
        config_path=kwargs.get("config_path"),
        advance_frame=True,
    )
    if isinstance(prep, StageAwareStepResult):
        return prep
    pattern = commit_pattern(
        runtime,
        prep,
        stage_payload=kwargs.get("stage_payload"),
        stage_id=kwargs.get("stage_id"),
        low_dim=kwargs.get("low_dim"),
        low_dim_window=kwargs.get("low_dim_window"),
        task_instruction=kwargs.get("task_instruction"),
    )
    track_for_step(runtime, prep, pattern)
    return render_step(runtime, prep, pattern)
