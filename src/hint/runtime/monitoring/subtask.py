"""Stage-free VLM subtask monitoring and publication of action updates."""
from hint.agents.fast.completion import pass_subtask_to_policy
from hint.agents.fast.monitor.subtasks import PICK_PLACE
from hint.agents.fast.monitor.types import GroundingHint, MonitorInput
from hint.core.contracts import Event
from hint.core.routing import FREE_MOVE_STAGE, GLOBAL_CAMERA, StageDecision, StageRoute
from hint.runtime.policy_view import task_loop, track_ready
from hint.runtime.session_state import commit_intent, session_identity
from hint.tasks.operations import current_target_placement_label, current_visual_target, resolve_policy_instruction


def definition(runtime):
    # A stage-free runtime assembled by hand may supply only a monitor.
    return getattr(runtime.fast_agent, "subtask", None) or PICK_PLACE


def action_decision(role, cameras, progress):
    """Adapt a subtask to the existing object/destination grounding hooks."""
    return StageDecision(
        stage_id=0, raw_stage_id=0, raw_stage=role, confirmed_stage=role,
        stage_changed=False, route=StageRoute(role, cameras), progress=progress,
    )


def completed_decision(runtime):
    return action_decision(FREE_MOVE_STAGE, (), 1.)


def _reported_failure(payload):
    if not isinstance(payload, dict):
        return False
    episode, version = session_identity()
    return (payload.get("execution_failed") is True or payload.get("event") == Event.EXECUTION_FAILED) and (
        payload.get("episode_id", episode) == episode and payload.get("intent_version", version) == version
    )


def prepare(runtime, prep, *, low_dim, low_dim_window, stage_payload, **kwargs):
    """Handle pending reviews and execution failures before the next Fast observation."""
    manager = runtime.subtask_manager
    state = prep.task_state
    tracker = runtime.tracking_plan or runtime.tracker_manager
    loop = task_loop(runtime)
    if loop:
        loop.observe(state, prep.images[GLOBAL_CAMERA])
        if loop.status != "active":
            return publish(runtime, state, prep.frame_idx)
        if _reported_failure(stage_payload):
            loop.request("failure")
            return publish(runtime, state, prep.frame_idx, event=Event.EXECUTION_FAILED)

    role = definition(runtime).role(manager)
    instruction = resolve_policy_instruction(
        stage_name=role,
        task_state=state, config=runtime.config,
    )
    if not instruction:
        raise ValueError("Monitoring requires an active instruction")
    previous = runtime.last_monitor
    active = previous.output_cameras[0] if previous and previous.output_cameras else GLOBAL_CAMERA
    current = tracker.states[active]
    grounding = None
    if track_ready(current) and current.bbox_xyxy is not None and active in prep.images:
        size = prep.images[active].size
        box = tuple(round(1000 * v / d) for v, d in zip(current.bbox_xyxy, size * 2))
        grounding = GroundingHint(active, box)
        if loop and manager.placing and active == GLOBAL_CAMERA:
            loop.observe_placement(state, box)
    return MonitorInput(
        prep.images, prep.robot_state, low_dim=low_dim, low_dim_window=low_dim_window,
        instruction=instruction, placing=getattr(manager, "placing", False),
        active_target=current_visual_target(state, role), subtask_index=state.progress_idx,
        destination=current_target_placement_label(state).replace("_", " "),
        grounding=grounding, tracking_valid=track_ready(current),
        global_lost=bool(tracker.states[GLOBAL_CAMERA].metadata.get("tracking_frozen")),
        wrist_lost=active != GLOBAL_CAMERA and not current.valid and current.lost_count > 0,
    )


def commit(runtime, prep, prediction, monitor_ms, **kwargs):
    transition = definition(runtime).advance(
        runtime.subtask_manager, prep.task_state, prediction, task_loop(runtime),
    )
    return publish(runtime, prep.task_state, prep.frame_idx, transition.cameras,
                   transition.event, transition.progress, prediction, monitor_ms)


def publish(runtime, state, frame_idx, cameras=(), event=Event.CONTINUE, progress=0.,
            observed=None, monitor_ms=0.):
    from hint.runtime.pipeline import MonitorUpdate

    manager = runtime.subtask_manager
    tracker = runtime.tracking_plan or runtime.tracker_manager
    previous = runtime.last_monitor
    advanced = event == Event.SUBTASK_COMPLETED
    joint = runtime.slow_agent.joint
    local_tracking_only = False
    if cameras and joint and joint.global_only:
        # A wrist vote during Pick only propagates the existing track.
        # Place can always restart locally from its fixed container box.
        local_tracking_only = joint.fixed_destinations if manager.placing else cameras != (GLOBAL_CAMERA,)
        cameras = (GLOBAL_CAMERA,)
    changed = previous is not None and previous.output_cameras != cameras
    if changed or event != Event.CONTINUE:
        runtime.epoch += 1
        tracker.reset()
        if changed and event == Event.CONTINUE:
            event = Event.VIEW_CHANGED if cameras else Event.REVIEW_PENDING
    if (event in (Event.CONTINUE, Event.VIEW_CHANGED) and not getattr(manager, "placing", False)
            and observed and observed.camera == observed.open_wrist and not runtime.slow_agent.joint):
        # The wrist can be selected before opening, or lost later during
        # approach. Make one new local seed available per monitor observation.
        tracker.states[observed.camera].metadata["gripper_open"] = True

    if joint and joint.loop and joint.loop.status == "completed":
        progress = 1.
    decision = action_decision(definition(runtime).role(manager), cameras, progress)
    instruction = prompt = target = ""
    if cameras:
        instruction = resolve_policy_instruction(
            stage_name=decision.confirmed_stage, task_state=state, config=runtime.config,
        )
        if joint:
            prompt = target = joint.prepare(state, decision, event)
        else:
            target = current_visual_target(state, decision.confirmed_stage)
            prompt = f"the {target}" if target else ""
    intent = commit_intent(state, instruction=instruction, target=prompt)
    episode_id, _ = session_identity()
    update = MonitorUpdate(
        decision=decision, event=event, prompt=prompt, instruction=instruction,
        subtask_advanced=advanced, needs_reasoning=False, output_cameras=cameras,
        stage_skipped=False, local_tracking_only=local_tracking_only, frame_idx=frame_idx, epoch=runtime.epoch,
        metadata={
            "episode_id": episode_id, "intent_version": intent.version,
            "event": event.value, "subtask_advanced": advanced,
            "pass_instruction_to_policy": pass_subtask_to_policy(runtime.config),
            "subtask": instruction or None, "active_subtask": instruction or None,
            "active_target": target, "progress_idx": state.progress_idx,
            "confirmed_progress": progress, "epoch": runtime.epoch,
            "monitor_ms": monitor_ms,
            "camera_scores": observed.camera_scores if observed else {},
            "observed_action": observed.action.name if observed and observed.action else None,
            "visual_progress": observed.visual_progress if observed else None,
            "visual_success": observed.visual_success if observed else None,
            "visual_failure": observed.visual_failure if observed else None,
            "motion_available": observed.motion_available if observed else None,
        },
    )
    return runtime.machine.on_monitor(update, invalidate=event != Event.CONTINUE)
