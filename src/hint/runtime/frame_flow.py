"""Split the stage-aware step into pattern, reasoning and render.

``/step`` still runs them on one frame, in the original order: classify and
route, propagate the current track, then re-ground when that decision asks for
it, then paint. The new endpoints run those pieces on different frames.
"""

from __future__ import annotations

import time
from typing import Any

from PIL import Image

from hint.agents.fast.completion import pass_subtask_to_policy
from hint.core.contracts import Event, ReasoningRequest
from hint.core.routing import (
    FREE_MOVE_STAGE,
    GLOBAL_CAMERA,
    TRANSPORT_CONTACT_STAGE,
    StageDecision,
    StageRoute,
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
from hint.agents.fast.monitor.types import MonitorInput, StagePrediction
from hint.tasks.operations import current_visual_target, is_task_complete, resolve_policy_instruction
from hint.runtime.inference_context import tracking_inference
from hint.tools.profiling import PROFILER
from hint.agents.fast.tracking.state import global_render_mode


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
            if runtime.router is None:
                completed_decision = _action_decision(False, (), 1.)
            else:
                completed_decision = runtime.router.decide(
                    StageClassifierOutput.from_payload(
                        None,
                        default_stage=runtime.router.registry.default_stage_name,
                        default_stage_id=runtime.router.registry.default_stage_id,
                    )
                )
            PROFILER.set_stage(completed_decision.confirmed_stage, completed_decision.stage_id)
            episode_id, version = session_identity()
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
                    "episode_id": episode_id, "intent_version": version, "epoch": runtime.epoch,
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


def _action_decision(placing, cameras, progress):
    """Adapt an action to the existing object/destination grounding hooks only."""
    role = TRANSPORT_CONTACT_STAGE if placing else FREE_MOVE_STAGE
    return StageDecision(
        stage_id=0, raw_stage_id=0, raw_stage=role, confirmed_stage=role,
        stage_changed=False, route=StageRoute(role, cameras, ""), progress=progress,
    )


def _commit_action(runtime, prep, low_dim, low_dim_window):
    """Monitor a complete instruction without consulting a pattern or stage table."""
    from hint.runtime.pipeline import PatternUpdate

    monitor = runtime.fast_agent.monitor
    manager = runtime.subtask_manager
    state = prep.task_state
    tracker = runtime.tracker_manager

    def instruction_for_action():
        return resolve_policy_instruction(
            stage_name=TRANSPORT_CONTACT_STAGE if manager.placing else FREE_MOVE_STAGE,
            task_state=state, config=runtime.config,
        )

    instruction = instruction_for_action()
    if not instruction:
        raise ValueError("Pick/place monitoring requires a planned object and destination")
    previous = runtime.last_pattern
    active = previous.output_cameras[0] if previous and previous.output_cameras else GLOBAL_CAMERA
    current = tracker.states[active]
    started = time.perf_counter()
    observed = monitor.update(MonitorInput(
        prep.images, prep.robot_state, low_dim=low_dim, low_dim_window=low_dim_window,
        instruction=instruction, placing=manager.placing,
        tracking_valid=current.valid,
        global_lost=bool(tracker.states[GLOBAL_CAMERA].metadata.get("tracking_frozen")),
        wrist_lost=active != GLOBAL_CAMERA and not current.valid and current.lost_count > 0,
    ))
    monitor_ms = (time.perf_counter() - started) * 1000
    event = Event(observed.event)
    cameras = (observed.camera,)
    progress = observed.progress
    if observed.complete:
        manager.complete_action(state)
        finished = is_task_complete(state)
        instruction = "" if finished else instruction_for_action()
        cameras = () if finished else (GLOBAL_CAMERA,)
        progress = 1. if finished else 0.
    changed = previous is not None and previous.output_cameras != cameras
    if changed or event != Event.CONTINUE:
        runtime.epoch += 1
        tracker.reset()
        if changed and event == Event.CONTINUE:
            event = Event.VIEW_CHANGED
    if (event in (Event.CONTINUE, Event.VIEW_CHANGED) and not manager.placing
            and observed.camera == observed.open_wrist and not runtime.slow_agent.joint):
        # The wrist can be selected before opening, or lost later during
        # approach. Make one new local seed available per monitor observation.
        tracker.states[observed.camera].metadata["gripper_open"] = True

    decision = _action_decision(manager.placing, cameras, progress)
    joint = runtime.slow_agent.joint
    if joint:
        prompt = target = joint.prepare(state, decision, event)
    else:
        target = current_visual_target(state, decision.confirmed_stage)
        prompt = f"the {target}" if target else ""
    intent = commit_intent(state, instruction=instruction, target=prompt)
    episode_id, _ = session_identity()
    pattern = PatternUpdate(
        decision=decision, event=event, prompt=prompt, instruction=instruction,
        subtask_advanced=observed.complete, needs_reasoning=False, output_cameras=cameras,
        stage_skipped=False, frame_idx=prep.frame_idx, epoch=runtime.epoch,
        metadata={
            "episode_id": episode_id, "intent_version": intent.version,
            "event": event.value, "subtask_advanced": observed.complete,
            "pass_instruction_to_policy": pass_subtask_to_policy(runtime.config),
            "subtask": instruction or None, "active_subtask": instruction or None,
            "active_target": target, "progress_idx": state.progress_idx,
            "confirmed_progress": progress, "epoch": runtime.epoch,
            "monitor_ms": monitor_ms,
            "camera_scores": observed.camera_scores,
            "visual_progress": observed.visual_progress,
        },
    )
    _refresh_reasoning(runtime, pattern)
    runtime.last_pattern = pattern
    return pattern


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

    if runtime.router is None:
        return _commit_action(runtime, prep, low_dim, low_dim_window)

    images = prep.images
    task_state = prep.task_state
    default_stage = runtime.router.registry.default_stage_name
    default_stage_id = runtime.router.registry.default_stage_id
    prediction: StagePrediction | None = None
    if runtime.fast_agent.monitor is not None and stage_id is None and stage_payload is None:
        active_stage = runtime.router.registry.get(
            runtime.router.stabilizer.confirmed_stage_id
        ).name
        started = time.perf_counter()
        prediction = runtime.fast_agent.monitor.update(MonitorInput(
            images, prep.robot_state, low_dim=low_dim,
            low_dim_window=low_dim_window,
            instruction=resolve_policy_instruction(
                stage_name=active_stage, task_state=task_state, config=runtime.config
            ),
            active_target=str(current_visual_target(task_state, active_stage) or ""),
            stage_id=runtime.router.stabilizer.confirmed_stage_id,
        ))
        monitor_ms = (time.perf_counter() - started) * 1000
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
    joint = runtime.slow_agent.joint
    failed = monitoring.event == Event.EXECUTION_FAILED
    completed = monitoring.event == Event.SUBTASK_COMPLETED
    subtask_advanced = False
    if joint:
        lost = monitoring.event == Event.GROUNDING_LOST
        subtask_advanced = runtime.subtask_manager.observe(
            decision=decision, task_state=task_state, execution_failed=failed,
            completed=completed, grounding_lost=lost,
        )
        if failed or lost:
            runtime.tracker_manager.reset()
        output_cameras = () if is_task_complete(task_state) else tuple(
            camera for camera in output_cameras if camera in images
        )
    elif runtime.config.get("agents", {}).get("fast", {}).get("backend", "router") == "router":
        subtask_advanced = runtime.subtask_manager.observe(decision=decision, task_state=task_state)
    if subtask_advanced or decision.stage_changed:
        runtime.intent_override = None
    if not joint and (failed or completed):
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
    event = Event.SUBTASK_COMPLETED if subtask_advanced else monitoring.event
    active_subtask = runtime.subtask_manager.current_subtask(task_state)
    prompt = runtime.slow_agent.target_phrase(
        decision=decision,
        images=images,
        task_state=task_state,
        task_instruction=task_instruction,
        event=event,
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
    defer = False
    if joint:
        defer = runtime.tracker_manager.route_joint_tracks(decision, output_cameras, joint.key)
    else:
        runtime.tracker_manager.drop_unrouted_tracks(decision)
    confirmed_progress = decision.progress
    pattern = PatternUpdate(
        decision=decision,
        event=event,
        prompt=prompt,
        instruction=instruction,
        subtask_advanced=subtask_advanced,
        needs_reasoning=False,
        defer_grounding=defer,
        output_cameras=tuple(output_cameras),
        stage_skipped=stage_skipped,
        frame_idx=prep.frame_idx,
        epoch=runtime.epoch,
        metadata={
            "episode_id": episode_id,
            "intent_version": intent.version,
            "event": event.value,
            "subtask_advanced": subtask_advanced,
            "pass_instruction_to_policy": pass_subtask_to_policy(runtime.config),
            "active_subtask": instruction if joint else (active_subtask.description if active_subtask else None),
            "active_label": active_subtask.label if active_subtask else None,
            "active_target": (
                current_visual_target(task_state, decision.confirmed_stage)
                if task_state is not None
                else None
            ),
            "progress_idx": task_state.progress_idx if task_state is not None else None,
            "target_word": task_state.target_word if task_state is not None else None,
            "predicted_stage_id": stage_id if predict_confidence is not None else None,
            **({"monitor_ms": monitor_ms} if prediction is not None else {}),
            "predict_confidence": predict_confidence,
            "predict_progress": prediction.progress if prediction is not None else None,
            "confirmed_progress": confirmed_progress,
            "epoch": runtime.epoch,
        },
    )
    _refresh_reasoning(runtime, pattern, subtask_advanced)
    runtime.last_pattern = pattern
    return pattern


def _refresh_reasoning(runtime, pattern, advanced=False):
    tracker = runtime.tracker_manager
    joint = runtime.slow_agent.joint
    if joint:
        pattern.needs_reasoning = not pattern.defer_grounding and any(
            tracker.joint_due(camera, pattern.frame_idx, joint.retry_frames)
            for camera in pattern.output_cameras
        )
        pattern.metadata["reasoning_request"] = joint.request if pattern.needs_reasoning else None
        pattern.metadata["subtask"] = pattern.instruction or None
    else:
        pattern.needs_reasoning = tracker.needs_reasoning(
            pattern.decision, pattern.prompt, subtask_advanced=advanced
        )
    pattern.metadata["needs_reasoning"] = pattern.needs_reasoning


def _ground_joint(runtime, pattern, images, task_state):
    tracker = runtime.tracker_manager
    joint = runtime.slow_agent.joint
    for camera in pattern.output_cameras:
        if camera not in images or not tracker.joint_due(camera, pattern.frame_idx, joint.retry_frames):
            continue
        request = joint.request
        selection = joint.ground(
            camera=camera, image=images[camera], decision=pattern.decision,
            task_state=task_state, prompt=pattern.prompt,
        )
        if request == ReasoningRequest.PLAN_AND_GROUND:
            pattern.prompt = current_visual_target(task_state, pattern.decision.confirmed_stage)
            pattern.instruction = resolve_policy_instruction(
                stage_name=pattern.decision.confirmed_stage, task_state=task_state,
            )
            intent = commit_intent(task_state, instruction=pattern.instruction, target=pattern.prompt)
            pattern.metadata.update(
                intent_version=intent.version, active_subtask=intent.instruction,
                active_target=intent.target, active_label=task_state.target_labels[intent.subtask_index],
            )
        tracker.ground_camera(
            camera=camera, image=images[camera], prompt=pattern.prompt, frame_idx=pattern.frame_idx,
            stage_name=pattern.decision.confirmed_stage, task_state=task_state, selection=selection,
        )
        tracker.states[camera].metadata["intent_key"] = joint.key


def _apply_grounding(runtime, pattern, images, task_state, *, force=False):
    """Propagate first for /step. A split /reason uses the new frame directly."""
    tracker = runtime.tracker_manager
    with tracking_inference():
        if runtime.slow_agent.joint:
            if not force:
                tracker.update_existing(images, active_cameras=pattern.output_cameras)
            if force or not pattern.defer_grounding:
                _ground_joint(runtime, pattern, images, task_state)
            _refresh_reasoning(runtime, pattern)
            return

        decision = pattern.decision
        kwargs = dict(
            frame_idx=pattern.frame_idx, images=images, decision=decision, prompt=pattern.prompt,
            target_letter=current_visual_target(task_state, decision.confirmed_stage),
            task_state=task_state,
        )
        if force:
            tracker.apply_stage_decision(**kwargs, force=True)
            _refresh_reasoning(runtime, pattern)
        else:
            runtime.fast_agent.intent_manager.update(active_cameras=pattern.output_cameras, **kwargs)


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
        stage=decision.confirmed_stage if decision.stage_id else pattern.instruction,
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
        output_cameras=pattern.output_cameras,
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
    _apply_grounding(runtime, pattern, images, get_task_state(), force=True)
    runtime.epoch += 1
    pattern.epoch = runtime.epoch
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
    with tracking_inference(synchronize=True):
        tracker = runtime.tracker_manager
        tracker.update_existing(prep.images, active_cameras=pattern.output_cameras)
        for camera in pattern.output_cameras:
            state = tracker.states[camera]
            if not state.valid and state.metadata.get("gripper_open") and camera in prep.images:
                tracker.ground_camera(
                    camera=camera, image=prep.images[camera], prompt=pattern.prompt,
                    frame_idx=pattern.frame_idx, stage_name=pattern.decision.confirmed_stage,
                    task_state=prep.task_state, seed_only=True,
                )
    sam_ms = (time.perf_counter() - t_sam) * 1000.0
    _refresh_reasoning(runtime, pattern)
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
    _apply_grounding(runtime, pattern, prep.images, prep.task_state)
    return render_step(runtime, prep, pattern)
