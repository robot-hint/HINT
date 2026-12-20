"""Derive the wire decision once, without triggering inference or changing the intent."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from hint.core.contracts import ReasoningRequest
from hint.runtime.grounding.recovery import RegroundBudget
from hint.runtime.session_state import get_task_state
from hint.tasks.operations import is_task_complete


class PolicyMode(Enum):
    GUIDED = auto()
    RAW_SUBTASK = auto()
    RAW_EPISODE = auto()
    WAIT = auto()


@dataclass(frozen=True)
class PolicyView:
    """Policy readiness is optional for Router. A due raw retry can still need reasoning."""
    mode: PolicyMode
    needs_reasoning: bool
    status: str | None = None
    request: ReasoningRequest | None = None

    def publish(self, update, *, joint=False):
        meta = update.metadata
        update.needs_reasoning = meta["needs_reasoning"] = self.needs_reasoning
        if joint:
            meta["reasoning_request"] = self.request
        if self.status is not None:
            meta.update(task_status=self.status,
                        policy_ready=self.mode in (PolicyMode.GUIDED, PolicyMode.RAW_SUBTASK))
        if self.mode == PolicyMode.RAW_SUBTASK:
            meta["raw_subtask"] = True


def task_loop(runtime):
    joint = runtime.slow_agent.joint
    return joint.loop if joint else None


def track_ready(state):
    return state.valid and not state.metadata.get("tracking_frozen")


def _joint_view(joint, tracker, update):
    loop = joint.loop
    meta = update.metadata
    if loop:
        meta.update(retry_count=loop.retries, verified_transfers=loop.verified_transfers,
                    raw_subtask=loop.raw_until is not None)
        if loop.status == "completed":
            meta["fallback"] = "task_complete"
        if loop.status != "active":
            request = ReasoningRequest.REVIEW_SCENE if loop.due else None
            mode = PolicyMode.RAW_EPISODE if loop.status == "completed" else PolicyMode.WAIT
            return PolicyView(mode, loop.due, loop.status, request)

    meta["subtask"] = update.instruction or None
    cameras = update.output_cameras
    if update.local_tracking_only:
        if any(track_ready(tracker.states[c]) for c in cameras):
            meta["raw_subtask"] = False
            return PolicyView(PolicyMode.GUIDED, False, "active")
        return PolicyView(PolicyMode.RAW_SUBTASK, False, "active")
    ready = loop and any(track_ready(tracker.states[c]) for c in cameras)
    if loop and loop.multiview and cameras:
        due = not ready and loop.recovery_due
    else:
        due = not update.defer_grounding and any(
            tracker.joint_due(camera, update.frame_idx, joint.retry_frames) for camera in cameras
        )
    request = joint.request if due else None
    if not loop:
        # Losing the overlay during approach must not invalidate the policy's action chunk.
        status = "active" if joint.global_only else None
        return PolicyView(PolicyMode.GUIDED, due, status, request)
    mode = PolicyMode.GUIDED if ready else PolicyMode.WAIT
    if loop.raw_until is not None:
        mode = PolicyMode.RAW_SUBTASK
    return PolicyView(mode, due, loop.status, request)


def _router_view(runtime, update, due):
    budget = RegroundBudget.for_update(runtime, update)
    if budget and budget.exhausted(runtime):
        if (update.instruction or "").strip():
            return PolicyView(PolicyMode.RAW_SUBTASK, False, "active")
    elif update.metadata.get("raw_subtask"):
        update.metadata["raw_subtask"] = False
    return PolicyView(PolicyMode.GUIDED, due)


def apply_reground_cap(runtime, update):
    """Re-evaluate just the cap after counting a forced independent grounding."""
    agent = getattr(runtime, "slow_agent", None)
    if agent is not None and getattr(agent, "joint", None) is None:
        _router_view(runtime, update, update.needs_reasoning).publish(update)


def refresh_reasoning(runtime, update, advanced=False):
    tracker = runtime.tracking_plan or runtime.tracker_manager
    joint = runtime.slow_agent.joint
    if joint:
        view = _joint_view(joint, tracker, update)
    elif update.defer_grounding:
        view = PolicyView(PolicyMode.RAW_SUBTASK, False, "active")
    else:
        due = tracker.needs_reasoning(update.decision, update.prompt, subtask_advanced=advanced)
        view = _router_view(runtime, update, due)
    if not task_loop(runtime) and not update.output_cameras and is_task_complete(get_task_state()):
        view = PolicyView(PolicyMode.RAW_EPISODE, False, "completed", view.request)
    view.publish(update, joint=bool(joint))
