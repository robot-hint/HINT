"""Separate semantic reconsideration from spatial maintenance events."""
from hint.core.contracts import Event


class EventPolicy:
    def decide(self, *, stage_changed=False, subtask_completed=False,
               execution_failed=False, grounding_lost=False) -> Event:
        if execution_failed:
            return Event.EXECUTION_FAILED
        if subtask_completed:
            return Event.SUBTASK_COMPLETED
        if grounding_lost:
            return Event.GROUNDING_LOST
        if stage_changed:
            return Event.VIEW_CHANGED
        return Event.CONTINUE
