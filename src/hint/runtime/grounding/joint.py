"""Joint planning, per-view acquisition and closed-loop scene review."""
from enum import Enum, auto

from hint.core.contracts import ReasoningRequest
from hint.core.routing import GLOBAL_CAMERA, TRANSPORT_CONTACT_STAGE
from hint.runtime.monitoring import subtask
from hint.runtime.policy_view import refresh_reasoning, track_ready
from hint.runtime.session_state import commit_intent
from hint.tasks.operations import current_visual_target, resolve_policy_instruction


def apply(runtime, update, images, task_state, *, force):
    loop = runtime.slow_agent.joint.loop
    if loop and loop.status != "active":
        if loop.due and GLOBAL_CAMERA in images:
            return _review_scene(runtime, update, images, task_state)
        return update
    if not force:
        runtime.tracker_manager.update_existing(images, active_cameras=update.output_cameras)
        runtime.machine.confirm_propagation(update)
    if update.local_tracking_only:
        restore_destination(runtime, update, images, task_state)
    elif force or not update.defer_grounding:
        _ground_joint(runtime, update, images, task_state)
    refresh_reasoning(runtime, update)
    return update


def restore_destination(runtime, update, images, task_state):
    """Initialize or recover the global Place track without a slow request."""
    if update.decision.confirmed_stage != TRANSPORT_CONTACT_STAGE or GLOBAL_CAMERA not in images:
        return
    tracker = runtime.tracker_manager
    if track_ready(tracker.states[GLOBAL_CAMERA]):
        return
    image = images[GLOBAL_CAMERA]
    selection = runtime.slow_agent.joint.destination_selection(image, task_state, update.metadata["progress_idx"])
    if selection:
        tracker.ground_camera(
            camera=GLOBAL_CAMERA, image=image, prompt=update.prompt, frame_idx=update.frame_idx,
            stage_name=update.decision.confirmed_stage, task_state=task_state, selection=selection,
        )


def _relocate(runtime, update, images, state):
    """Recover within the committed subtask. Only the tracker owner enters here."""
    joint = runtime.slow_agent.joint
    tracker = runtime.tracker_manager
    preferred = update.output_cameras[0]
    tracker.reset()
    for camera, selection in joint.relocate(images, update.instruction, update.prompt, preferred):
        if camera in joint.loop.unconfirmed_views:
            continue
        if not _seed_joint(runtime, update, state, camera, images[camera], selection):
            continue
        if camera != preferred:
            update.output_cameras = (camera,)
            update.decision = subtask.action_decision(
                subtask.definition(runtime).role(runtime.subtask_manager), update.output_cameras, update.decision.progress,
            )
        joint.localized = True
        joint.failed = False
        # On an ordinary handoff to the requested camera, keep Fast routing enabled.
        joint.loop.recover(camera, tracked=True, hold=camera != preferred)
        print(f"[recovery] target={update.prompt!r} view={preferred}->{camera} tracked=True", flush=True)
        return
    tracker.reset()
    joint.loop.recover(preferred, tracked=False)
    print(f"[recovery] target={update.prompt!r} views={list(images)} input=raw_subtask", flush=True)


class TargetAction(Enum):
    SKIP = auto()
    RELOCATE = auto()
    GROUND = auto()


def _target_action(joint, tracker, camera, images, frame_idx):
    loop = joint.loop
    if loop and loop.multiview:
        current = tracker.states[camera]
        if track_ready(current) or not loop.recovery_due:
            return TargetAction.SKIP
        previously_seen = joint.localized or loop.recovery_camera or current.last_grounded_frame_idx is not None
        if joint.request == ReasoningRequest.GROUND and (previously_seen or camera not in images):
            return TargetAction.RELOCATE
    if camera in images and tracker.joint_due(camera, frame_idx, joint.retry_frames):
        return TargetAction.GROUND
    return TargetAction.SKIP


def _ground_joint(runtime, update, images, task_state):
    tracker = runtime.tracker_manager
    joint = runtime.slow_agent.joint
    for camera in update.output_cameras:
        request = joint.request
        action = _target_action(joint, tracker, camera, images, update.frame_idx)
        if action is TargetAction.SKIP:
            continue
        if action is TargetAction.RELOCATE:
            return _relocate(runtime, update, images, task_state)
        selection = joint.ground(
            camera=camera, image=images[camera], decision=update.decision,
            task_state=task_state, prompt=update.prompt,
        )
        if request == ReasoningRequest.PLAN_AND_GROUND:
            update.prompt = current_visual_target(task_state, update.decision.confirmed_stage)
            update.instruction = resolve_policy_instruction(
                stage_name=update.decision.confirmed_stage, task_state=task_state,
            )
            intent = commit_intent(task_state, instruction=update.instruction, target=update.prompt)
            update.metadata.update(
                intent_version=intent.version, active_subtask=intent.instruction,
                active_target=intent.target, active_label=task_state.target_labels[intent.subtask_index],
            )
        _seed_joint(runtime, update, task_state, camera, images[camera], selection)


def _seed_joint(runtime, update, task_state, camera, image, selection):
    tracker = runtime.tracker_manager
    valid = tracker.ground_camera(
        camera=camera, image=image, prompt=update.prompt, frame_idx=update.frame_idx,
        stage_name=update.decision.confirmed_stage, task_state=task_state, selection=selection,
    )
    tracker.states[camera].metadata["intent_key"] = runtime.slow_agent.joint.key
    return valid


def _review_scene(runtime, update, images, state):
    image = images[GLOBAL_CAMERA]
    joint = runtime.slow_agent.joint
    loop = joint.loop
    manager = runtime.subtask_manager
    reason = loop.reason
    result = joint.review(image, state, manager.placing, views=images)
    event = loop.commit(result, state, manager, image)
    print(f"[review] reason={reason} outcome={result.outcome} status={loop.status} "
          f"retries={loop.retries} uncertain={loop.uncertain}", flush=True)
    runtime.fast_agent.monitor.reset()
    cameras = (result.camera,) if loop.status == "active" else ()
    updated = subtask.publish(runtime, state, update.frame_idx, cameras, event)
    if not cameras:
        return updated
    joint.request = ReasoningRequest.GROUND
    if result.selection is not None:
        joint.localized = True
        joint.failed = False
        valid = _seed_joint(runtime, updated, state, result.camera, images[result.camera], result.selection)
        if valid and loop.multiview and result.camera != GLOBAL_CAMERA:
            loop.recover(result.camera, tracked=True)
    elif loop.multiview:
        _relocate(runtime, updated, images, state)
    refresh_reasoning(runtime, updated)
    return updated
