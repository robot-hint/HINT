"""Verify pick/place effects and retry unfinished transfers within one episode."""
from __future__ import annotations

from dataclasses import dataclass
from time import monotonic

from hint.agents.slow.semantic_grounder.selection import GroundingSelection
from hint.core.contracts import Event
from hint.core.routing import GLOBAL_CAMERA


def destination_name(name):
    return name.strip().lower().replace("_", " ").removeprefix("the ")


@dataclass
class SceneReview:
    outcome: str
    remaining: list[tuple[str, str]]
    selection: GroundingSelection | None = None
    camera: str = GLOBAL_CAMERA


class TaskLoop:
    """Choose which transfers require review. Completion lasts until reset."""

    def __init__(self, settings):
        execution = settings.get("execution", {})
        verification = settings.get("verification", {})
        self.trigger = verification.get("trigger", "each_transfer")
        if self.trigger not in ("each_transfer", "final"):
            raise ValueError("closed_loop.verification.trigger must be each_transfer or final")
        self.verified_transfers = 0
        self.timeout = execution.get("timeout_sec", 30)
        self.max_retries = execution.get("max_retries", 2)
        self.settle = verification.get("settle_sec", 0.3)
        self.retry_interval = verification.get("retry_interval_sec", 1.0)
        self.max_checks = verification.get("max_checks", 3)
        self.multiview = settings.get("multiview_recovery", False)
        self.raw_retry_sec = float(settings.get("raw_retry_sec", 3.0))
        self.recovery_camera = self.raw_until = None
        self.unconfirmed_views = set()
        self.status = "active"
        self.reason = ""
        self.evidence = None
        self.due = False
        self.retries = self.uncertain = 0
        self.before = self.deadline = None
        self.placement_boxes = {}
        self.active_placement = None

    def observe_placement(self, state, box):
        """Keep the global destination across wrist handoffs, scoped to this Place."""
        name = state.target_placements[state.progress_idx]
        self.placement_boxes[destination_name(name)] = box
        self.active_placement = (state.progress_idx, name)

    def needs_verification(self, state):
        return self.trigger == "each_transfer" or self.retries > 0 or state.progress_idx + 1 >= len(state.target_labels)

    def recover(self, camera, *, tracked, hold=True):
        # Keep a hand-driven camera vote from immediately undoing a recovery.
        self.recovery_camera = camera if hold else None
        self.raw_until = None if tracked else monotonic() + self.raw_retry_sec
        if tracked:
            # SAM initialization alone does not establish a usable track.
            self.unconfirmed_views.add(camera)
        else:
            self.unconfirmed_views.clear()

    @property
    def recovery_due(self):
        return self.raw_until is None or monotonic() >= self.raw_until

    def start_action(self):
        self.evidence = None
        self.active_placement = None
        self.unconfirmed_views.clear()
        self.recovery_camera = self.raw_until = None
        self.deadline = monotonic() + self.timeout if self.timeout else None

    def observe(self, state, image):
        if self.status == "reviewing":
            self.due = monotonic() >= self.deadline
        elif self.status == "active":
            if state.progress_idx >= len(state.target_labels):
                self.status = "completed"
            elif self.before is None:
                self.before = image.copy()
                self.start_action()
            elif self.deadline is not None and monotonic() >= self.deadline:
                self.request("timeout")

    def request(self, reason, *, evidence=None):
        self.evidence = evidence
        self.recovery_camera = self.raw_until = None
        self.status = "reviewing"
        self.reason = reason
        delay = self.settle if reason in ("place", "action") else 0
        self.deadline = monotonic() + delay
        self.due = delay <= 0

    def retry(self, state, manager, *, placing):
        if self.retries >= self.max_retries and not self.multiview:
            self.status = "blocked"
            return
        state.metadata.pop("global_seeds", None)
        self.retries += 1
        manager.placing = placing
        self.status = "active"
        self.reason = ""
        self.start_action()

    def commit(self, result, state, manager, image):
        """Replace only unfinished work. Retries preserve the original pair and cursor."""
        self.due = False
        outcome = result.outcome
        if outcome == "uncertain":
            self.uncertain += 1
            self.deadline = monotonic() + self.retry_interval
            if self.uncertain < self.max_checks:
                return Event.CONTINUE
            if not self.multiview:
                self.status = "blocked"
                return Event.CONTINUE
            # No visual verdict. Preserve the pair, phase and before image.
            self.uncertain = 0
            self.status = "active"
            self.reason = ""
            self.start_action()
            return Event.GROUNDING_LOST

        self.uncertain = 0
        if outcome in ("retry", "retry_pick", "retry_place"):
            self.retry(state, manager, placing=outcome == "retry_place")
            if not manager.placing:
                self.before = image.copy()
            return Event.EXECUTION_FAILED

        state.metadata.pop("global_seeds", None)
        if outcome in ("placed", "completed"):
            manager.complete_action(state, single=outcome == "completed")
            self.verified_transfers += 1
        self.retries = 0
        idx = state.progress_idx
        state.target_labels[idx:] = [obj for obj, _ in result.remaining]
        state.target_placements[idx:] = [dest for _, dest in result.remaining]
        event = Event.SCENE_CHANGED if outcome == "removed" else Event.SUBTASK_COMPLETED
        if not result.remaining:
            self.status = "completed"
            self.before = None
            return event
        self.status = "active"
        self.reason = ""
        self.start_action()
        if not manager.placing:
            self.before = image.copy()
        return event
