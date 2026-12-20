"""Independent grounder retries. The joint agent owns a separate recovery policy."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RegroundBudget:
    """One current (ordered cameras, prompt) key, not a history of previous views."""

    key: tuple[tuple[str, ...], str]
    limit: int

    @classmethod
    def for_update(cls, runtime, update):
        agent = getattr(runtime, "slow_agent", None)
        if agent is None or getattr(agent, "joint", None) is not None or not update.output_cameras:
            return None
        grounding = (getattr(runtime, "config", None) or {}).get("grounding") or {}
        try:
            limit = int(grounding.get("max_reground_misses", 2))
        except (TypeError, ValueError):
            limit = 2
        return cls((tuple(update.output_cameras), update.prompt or ""), limit)

    def found(self, tracker):
        return tracker is not None and all(
            getattr(tracker.states.get(camera), "valid", False) for camera in self.key[0]
        )

    def record(self, runtime):
        """Only /reason consumes a retry. A successful attempt also binds the new key."""
        previous = runtime.reground_misses if runtime.reground_key == self.key else 0
        runtime.reground_key = self.key
        if self.found(runtime.tracker_manager):
            runtime.reground_misses = 0
            return
        runtime.reground_misses = previous + 1
        if runtime.reground_misses == self.limit:
            print(f"[reground] misses={self.limit} target={self.key[1]!r} "
                  f"cameras={list(self.key[0])} input=raw_subtask", flush=True)

    def exhausted(self, runtime):
        if runtime.reground_key != self.key:
            return False
        if self.found(runtime.tracking_plan or runtime.tracker_manager):
            runtime.reground_misses = 0
            return False
        return 0 < self.limit <= runtime.reground_misses


def note_reground_result(runtime, update):
    budget = RegroundBudget.for_update(runtime, update)
    if budget is not None:
        budget.record(runtime)
