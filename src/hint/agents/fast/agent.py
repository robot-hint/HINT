"""Fast monitoring: routing, progress events and grounded-intent maintenance."""
from hint.agents.fast.event_policy import EventPolicy
from hint.agents.fast.intent_manager import IntentManager
from hint.agents.fast.router.runtime.manipulation_pattern_router import ManipulationPatternRouter
from hint.agents.fast.router.runtime.predictor import build_stage_predictor
from hint.core.contracts import Event, MonitoringUpdate


class FastAgent:
    def __init__(self, config):
        self.router = ManipulationPatternRouter(config)
        self.predictor = build_stage_predictor(config)
        self.intent_manager = IntentManager(config)
        self.events = EventPolicy()
        self._previous_event = Event.CONTINUE

    def reset(self):
        self._previous_event = Event.CONTINUE
        self.router.reset()
        self.intent_manager.reset()
        if self.predictor is not None:
            self.predictor.reset()

    def observe(self, output, *, subtask_completed=False):
        decision = self.router.decide(output)
        proposed = Event(output.raw.get("event", "continue"))
        previous = self._previous_event
        self._previous_event = proposed
        if proposed == previous:
            proposed = Event.CONTINUE
        event = self.events.decide(
            stage_changed=decision.stage_changed,
            subtask_completed=subtask_completed or proposed == Event.SUBTASK_COMPLETED,
            execution_failed=proposed == Event.EXECUTION_FAILED,
            grounding_lost=proposed == Event.GROUNDING_LOST,
        )
        return MonitoringUpdate(decision, event, dict(output.raw))
