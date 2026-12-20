"""Provider-independent contracts exchanged by agents and the runtime."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from hint.core.routing import StageClassifierOutput, StageDecision
from hint.core.task_types import TaskContext, TaskState


class ReasoningRequest(str, Enum):
    PLAN_AND_GROUND = "plan_and_ground"
    GROUND = "ground"
    REVIEW_SCENE = "review_scene"


class Event(str, Enum):
    CONTINUE = "continue"
    REVIEW_PENDING = "review_pending"
    SCENE_CHANGED = "scene_changed"
    INITIALIZE = "initialize"
    PICK_COMPLETED = "pick_completed"
    SUBTASK_COMPLETED = "subtask_completed"
    EXECUTION_FAILED = "execution_failed"
    GROUNDING_LOST = "grounding_lost"
    VIEW_CHANGED = "view_changed"

    @property
    def reasoning_request(self) -> ReasoningRequest:
        """Which slow operation to request when the active route needs a box."""
        if self in (Event.INITIALIZE, Event.PICK_COMPLETED, Event.SUBTASK_COMPLETED):
            return ReasoningRequest.PLAN_AND_GROUND
        return ReasoningRequest.GROUND


@dataclass(frozen=True)
class ActionSpec:
    """Immutable semantic identity. Camera changes and tracker updates do not change it."""

    index: int
    name: str
    instruction: str
    target: str = ""
    destination: str = ""
    success_condition: str = ""


@dataclass(frozen=True)
class SemanticIntent:
    version: int
    subtask_index: int
    instruction: str
    target: str
    target_id: int | None = None
    placement_id: int | None = None


@dataclass(frozen=True)
class IntentProposal:
    subtask_index: int
    target_id: int | None
    placement_id: int | None
    instruction: str
    target: str


@dataclass(frozen=True)
class GroundingSnapshot:
    episode_id: str
    intent_version: int
    frame_id: int
    masks: dict[str, Any]
    confidence: dict[str, float | None]


@dataclass(frozen=True)
class MonitoringUpdate:
    decision: StageDecision
    event: Event = Event.CONTINUE
    evidence: dict[str, Any] = field(default_factory=dict)


class SlowAgentProtocol(Protocol):
    def initialize(self, *, image: Any, dino_client: Any,
                   recognition_padding: int, task_context: TaskContext | None) -> TaskState: ...
    def target_phrase(self, *, decision: StageDecision, images: dict[str, Any],
                      task_state: TaskState, task_instruction: str | None,
                      event: Event = Event.CONTINUE) -> str: ...
    def revise(self, *, images: dict[str, Any], task_state: TaskState,
               event: Event) -> IntentProposal: ...
    def reset(self) -> None: ...


class FastAgentProtocol(Protocol):
    def observe(self, output: StageClassifierOutput, *, subtask_completed: bool = False) -> MonitoringUpdate: ...
    def reset(self) -> None: ...
