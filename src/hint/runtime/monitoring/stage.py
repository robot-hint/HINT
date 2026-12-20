"""Stage-classifier strategy, including external annotations and slow intent revision."""
from dataclasses import dataclass

from hint.agents.fast.completion import pass_subtask_to_policy
from hint.agents.fast.monitor.types import MonitorInput
from hint.core.contracts import Event
from hint.core.routing import StageClassifierOutput
from hint.core.runtime_options import skipped_stages
from hint.runtime.session_state import commit_intent, commit_proposal, session_identity
from hint.tasks.operations import current_visual_target, is_task_complete, resolve_policy_instruction
from hint.tools.profiling import PROFILER


def completed_decision(runtime):
    registry = runtime.router.registry
    return runtime.router.decide(StageClassifierOutput.from_payload(
        None, default_stage=registry.default_stage_name, default_stage_id=registry.default_stage_id,
    ))


def prepare(runtime, prep, *, stage_id, stage_payload, low_dim, low_dim_window, **kwargs):
    if runtime.fast_agent.monitor is None or stage_id is not None or stage_payload is not None:
        return None
    active_id = runtime.router.stabilizer.confirmed_stage_id
    active_stage = runtime.router.registry.get(active_id).name
    return MonitorInput(
        prep.images, prep.robot_state, low_dim=low_dim, low_dim_window=low_dim_window,
        instruction=resolve_policy_instruction(
            stage_name=active_stage, task_state=prep.task_state, config=runtime.config
        ),
        active_target=str(current_visual_target(prep.task_state, active_stage) or ""),
        stage_id=active_id,
    )


@dataclass(frozen=True)
class StageTransition:
    cameras: tuple[str, ...]
    skipped: bool
    advanced: bool
    reset_tracks: bool
    event: Event


def _observe(runtime, prediction, stage_id, stage_payload):
    default_stage = runtime.router.registry.default_stage_name
    default_stage_id = runtime.router.registry.default_stage_id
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
    return runtime.fast_agent.observe(stage_output)


def _revise(runtime, task_state, images, event):
    episode, version = session_identity()
    proposal = runtime.slow_agent.revise(images=images, task_state=task_state, event=event)
    if not commit_proposal(proposal, expected_episode=episode, expected_version=version):
        return False
    runtime.intent_override = proposal
    runtime.slow_agent.reset()
    return True


def _transition(runtime, monitoring, task_state, images):
    reset_tracks = False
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
        reset_tracks = failed or lost
        output_cameras = () if is_task_complete(task_state) else tuple(
            camera for camera in output_cameras if camera in images
        )
    elif runtime.config.get("agents", {}).get("fast", {}).get("backend", "router") == "router":
        subtask_advanced = runtime.subtask_manager.observe(decision=decision, task_state=task_state)
    if subtask_advanced or decision.stage_changed:
        runtime.intent_override = None
    if not joint and (failed or completed):
        reset_tracks = _revise(runtime, task_state, images, monitoring.event)
    event = Event.SUBTASK_COMPLETED if subtask_advanced else monitoring.event
    return StageTransition(tuple(output_cameras), stage_skipped, subtask_advanced, reset_tracks, event)


def _intent(runtime, decision, task_state, images, task_instruction, event):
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
    return prompt, instruction


def commit(runtime, prep, prediction, monitor_ms, *, stage_id, stage_payload, task_instruction, **kwargs):
    from hint.runtime.pipeline import MonitorUpdate

    task_state = prep.task_state
    monitoring = _observe(runtime, prediction, stage_id, stage_payload)
    decision = monitoring.decision
    transition = _transition(runtime, monitoring, task_state, prep.images)
    active_subtask = runtime.subtask_manager.current_subtask(task_state)
    prompt, instruction = _intent(
        runtime, decision, task_state, prep.images, task_instruction, transition.event,
    )
    joint = runtime.slow_agent.joint
    predict_confidence = prediction.confidence if prediction is not None else None
    with runtime.decision_lock:
        tracker = runtime.tracking_plan or runtime.tracker_manager
        if transition.reset_tracks:
            tracker.reset()
        intent = commit_intent(task_state, instruction=instruction, target=prompt)
        episode_id, _ = session_identity()
        if decision.stage_changed:
            runtime.epoch += 1
        if joint:
            defer = tracker.route_joint_tracks(decision, transition.cameras, joint.key)
        else:
            cameras = transition.cameras if instruction and not is_task_complete(task_state) else ()
            defer = tracker.route_stage_tracks(decision, cameras)
        confirmed_progress = decision.progress
        update = MonitorUpdate(
            decision=decision,
            event=transition.event,
            prompt=prompt,
            instruction=instruction,
            subtask_advanced=transition.advanced,
            needs_reasoning=False,
            defer_grounding=defer,
            output_cameras=transition.cameras,
            stage_skipped=transition.skipped,
            frame_idx=prep.frame_idx,
            epoch=runtime.epoch,
            metadata={
                "episode_id": episode_id,
                "intent_version": intent.version,
                "event": transition.event.value,
                "subtask_advanced": transition.advanced,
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
        return runtime.machine.on_monitor(
            update, advanced=transition.advanced,
            invalidate=transition.event in (Event.EXECUTION_FAILED, Event.GROUNDING_LOST, Event.SUBTASK_COMPLETED),
        )
