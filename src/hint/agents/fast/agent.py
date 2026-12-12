"""Fast monitoring: routing, progress events and grounded-intent maintenance."""
from hint.agents.fast.event_policy import EventPolicy
from hint.agents.fast.intent_manager import IntentManager
from hint.agents.fast.router.runtime.manipulation_pattern_router import ManipulationPatternRouter
from hint.agents.fast.monitor import Monitor
from hint.agents.fast.monitor.router_monitor import build_stage_predictor
from hint.core.contracts import Event, MonitoringUpdate


class FastAgent:
    def __init__(self, config):
        fast = config.get("agents", {}).get("fast", {})
        self.monitor: Monitor | None
        if fast.get("backend") == "vlm" and fast.get("mode") == "pick_place":
            from hint.agents.fast.monitor.vlm_monitor import VLMMonitor
            self.monitor = VLMMonitor(config)
            self.router = self.predictor = None
        else:
            self.router = ManipulationPatternRouter(config)
            self.monitor = self.predictor = build_stage_predictor(config)
        self.intent_manager = IntentManager(config)
        self.events = EventPolicy()
        self._previous_event = Event.CONTINUE
        self._previous_cameras = None

    def reset(self):
        self._previous_event = Event.CONTINUE
        self._previous_cameras = None
        if self.monitor is not None:
            self.monitor.reset()
        if self.router is not None:
            self.router.reset()
        self.intent_manager.reset()

    def observe(self, output, *, subtask_completed=False):
        decision = self.router.decide(output)
        cameras = decision.route.cameras
        view_changed = self._previous_cameras is not None and cameras != self._previous_cameras
        self._previous_cameras = cameras
        proposed = (
            Event.EXECUTION_FAILED if output.raw.get("execution_failed") is True
            else Event(output.raw.get("event", "continue"))
        )
        previous = self._previous_event
        self._previous_event = proposed
        if proposed == previous:
            proposed = Event.CONTINUE
        event = self.events.decide(
            stage_changed=decision.stage_changed or view_changed or proposed == Event.VIEW_CHANGED,
            subtask_completed=subtask_completed or proposed == Event.SUBTASK_COMPLETED,
            execution_failed=proposed == Event.EXECUTION_FAILED,
            grounding_lost=proposed == Event.GROUNDING_LOST,
        )
        return MonitoringUpdate(decision, event, dict(output.raw))
