"""Stage-free VLM subtask definitions. Register additional implementations in SUBTASKS."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from hint.agents.fast.monitor.types import Monitor, MonitorPrediction
from hint.core.contracts import Event
from hint.core.routing import FREE_MOVE_STAGE, GLOBAL_CAMERA, TRANSPORT_CONTACT_STAGE
from hint.core.task_types import TaskState


@dataclass(frozen=True)
class Transition:
    cameras: tuple[str, ...]
    event: Event
    progress: float


class Subtask(Protocol):
    """Stateless adapter. Store episode data on the task, monitor or manager."""

    def build_monitor(self, config: dict) -> Monitor: ...
    def warmup(self, config: dict) -> None: ...
    def role(self, manager: Any) -> str: ...
    def advance(self, manager: Any, state: TaskState, observation: MonitorPrediction,
                loop: Any) -> Transition: ...


@dataclass(frozen=True)
class Transfer:
    single: bool = False

    def build_monitor(self, config):
        from hint.agents.fast.monitor.vlm_monitor import VLMMonitor
        return VLMMonitor(config)

    def warmup(self, config):
        from PIL import Image
        from hint.core.routing import ALL_CAMERAS
        self.build_monitor(config).predict(
            dict.fromkeys(ALL_CAMERAS, Image.new("RGB", (640, 480))),
            [0.] * 14, instruction="move the object", placing=False,
        )

    def role(self, manager):
        return TRANSPORT_CONTACT_STAGE if manager.placing else FREE_MOVE_STAGE

    def advance(self, manager, state, observation, loop):
        from hint.tasks.operations import is_task_complete

        event = Event(observation.event)
        camera = observation.camera
        failed = event == Event.EXECUTION_FAILED
        transfer_done = observation.complete and (self.single or manager.placing)
        if failed and manager.placing and (observation.empty_grasp or not loop):
            if loop:
                loop.retry(state, manager, placing=False)
                loop.before = None
            else:
                manager.placing = False
            cameras = () if loop and loop.status == "blocked" else (GLOBAL_CAMERA,)
            return Transition(cameras, event, 0.)
        if loop and (failed or (transfer_done and loop.needs_verification(state))):
            evidence = None
            if observation.action:
                evidence = dict(action=observation.action.name, target=observation.action.target,
                                success_condition=observation.action.success_condition,
                                visual_progress=observation.visual_progress, jaw_reopened=observation.jaw_reopened,
                                visual_failure=observation.visual_failure)
            reason = "action" if self.single else "place"
            loop.request("failure" if failed else reason, evidence=evidence)
            return Transition((), event if failed else Event.REVIEW_PENDING, 0.)
        if not observation.complete:
            if loop and loop.recovery_camera and event == Event.CONTINUE:
                camera = loop.recovery_camera
            return Transition((camera,), event, observation.progress)

        manager.complete_action(state, single=self.single)
        if not transfer_done:
            event = Event.PICK_COMPLETED
        if loop:
            if transfer_done:
                loop.before = None  # Snapshot the next transfer on its first observation.
            loop.start_action()
        if is_task_complete(state):
            return Transition((), event, 1.)
        return Transition((GLOBAL_CAMERA,), event, 0.)


PICK_PLACE = Transfer()
SINGLE_ACTION = Transfer(single=True)
SUBTASKS: dict[str, Subtask] = {"pick_place": PICK_PLACE, "single_action": SINGLE_ACTION}


def resolve_subtask(config: dict) -> Subtask | None:
    fast = config.get("agents", {}).get("fast", {})
    if fast.get("backend") != "vlm":
        return None
    name = fast["subtask_type"]
    if name not in SUBTASKS:
        raise ValueError(f"Unknown VLM subtask_type: {name!r}. Available: {sorted(SUBTASKS)}")
    return SUBTASKS[name]
