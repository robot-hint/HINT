"""Frame transitions shared by split and synchronous requests.

The runtime owns the episode data. Callers hold decision_lock for monitor and
render commits, or both server locks for a forced reasoning update.
"""
from __future__ import annotations

from dataclasses import replace

from hint.agents.fast.tracking.manager import TrackingPlan
from hint.core.contracts import Event
from hint.runtime.grounding.recovery import note_reground_result
from hint.runtime.policy_view import apply_reground_cap, refresh_reasoning, task_loop, track_ready


class FrameStateMachine:
    """Transitions over one runtime. No inference, rendering or separate state cache."""

    def __init__(self, runtime):
        self.runtime = runtime

    def on_monitor(self, update, *, invalidate, advanced=False):
        runtime = self.runtime
        refresh_reasoning(runtime, update, advanced)
        runtime.stamp_route(update, invalidate=invalidate)
        runtime.last_monitor = update
        return update

    def on_completed(self, result):
        from hint.runtime.pipeline import MonitorUpdate
        runtime = self.runtime
        result.metadata.update(policy_ready=False, task_status="completed")
        result.output_cameras = ()
        runtime.stamp_route(result)
        runtime.last_monitor = MonitorUpdate(
            decision=result.decision, event=Event.CONTINUE, prompt="", instruction="",
            subtask_advanced=False, needs_reasoning=False, output_cameras=(),
            stage_skipped=False, metadata=dict(result.metadata), frame_idx=result.frame_idx,
            epoch=runtime.epoch,
        )
        return result

    def current(self, endpoint):
        update = self.runtime.last_monitor
        if update is None:
            raise RuntimeError(f"call /monitor before /{endpoint}")
        return update

    def on_reason(self, update):
        runtime = self.runtime
        note_reground_result(runtime, update)
        apply_reground_cap(runtime, update)
        runtime.stamp_route(update)
        runtime.epoch += 1
        update.epoch = update.metadata["epoch"] = runtime.epoch
        return update

    def begin_render(self):
        runtime = self.runtime
        current = self.current("render")
        snapshot = replace(current, metadata=dict(current.metadata))
        runtime.consume_tracking_plan()
        runtime.tracking_plan = TrackingPlan(runtime.tracker_manager)
        return snapshot

    def stale(self, update):
        return self.runtime.route_version != update.metadata["route_version"]

    def confirm_propagation(self, update):
        """Only propagation on a subsequent frame confirms a multi-view seed."""
        runtime = self.runtime
        loop = task_loop(runtime)
        if loop and loop.unconfirmed_views and any(
            track_ready(runtime.tracker_manager.states[c]) for c in update.output_cameras
        ):
            loop.unconfirmed_views.clear()

    def on_tracking(self, snapshot):
        if self.stale(snapshot):
            return False
        runtime = self.runtime
        runtime.consume_tracking_plan()
        runtime.tracking_plan = TrackingPlan(runtime.tracker_manager)
        self.confirm_propagation(snapshot)
        refresh_reasoning(runtime, runtime.last_monitor)
        refresh_reasoning(runtime, snapshot)
        return True
