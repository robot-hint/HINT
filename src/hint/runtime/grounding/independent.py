"""Independent stage-aware grounding. Only the split /reason counts attempts."""
from hint.runtime.policy_view import refresh_reasoning
from hint.tasks.operations import current_visual_target


def apply(runtime, update, images, task_state, *, force):
    if update.defer_grounding:
        return update
    decision = update.decision
    kwargs = dict(
        frame_idx=update.frame_idx, images=images, decision=decision, prompt=update.prompt,
        verify_target=current_visual_target(task_state, decision.confirmed_stage),
        task_state=task_state,
    )
    if force:
        runtime.tracker_manager.apply_stage_decision(**kwargs, force=True)
        refresh_reasoning(runtime, update)
    else:
        runtime.fast_agent.intent_manager.update(active_cameras=update.output_cameras, **kwargs)
    return update
