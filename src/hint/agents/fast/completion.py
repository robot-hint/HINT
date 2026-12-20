"""Subtask memory/scheduler for long-horizon manipulation.

A long-horizon task is recognized once at reset (the target word plus the letter
blocks on the table, the toys to sort, the episode plan) and split into subtasks.
A subtask walks the four action patterns, which split by what the hand holds:

    free_move -> pre_contact -> dexterous_contact -> transport_contact -> free_move
    |------------ free: empty hand -----|------- contact: holding it -------|

This manager is the *memory* deciding which subtask is active as the robot moves
through those patterns, so every VLM/grounding call inside one subtask is
scheduled to the same target. The active subtask is *locked* for the whole
sequence: the phrase produced in ``pre_contact`` is the one chosen in
``free_move``, and a confirmed exit from contact starts the next subtask
once any configured placement evidence is satisfied.

The cursor lives on ``TaskState.progress_idx`` (the single source of truth that
the grounding prompt already reads), so this manager only schedules transitions;
it does not duplicate task state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from hint.core.routing import FREE_MOVE_STAGE, StageName
from hint.tasks.base import ACTION_PATTERNS

if TYPE_CHECKING:
    from hint.core.task_types import TaskState
    from hint.core.routing import StageDecision

_logger = logging.getLogger(__name__)

# A contact group can span multiple stage IDs and camera changes.
DEFAULT_COMPLETION_STAGES: tuple[StageName, ...] = ACTION_PATTERNS["contact"]


@dataclass(frozen=True)
class Subtask:
    """One unit of a long-horizon task (one letter, one toy, one insertion)."""

    index: int
    label: str
    category: str | None = None
    placement: str | None = None

    @property
    def description(self) -> str:
        suffix = f" -> {self.placement}" if self.placement else ""
        return f"subtask[{self.index}] {self.label.lower()}{suffix}"


def pass_subtask_to_policy(config: dict[str, Any] | None) -> bool:
    """Whether the active subtask sentence is forwarded as the policy prompt.

    Subtask scheduling still runs when this is false. The policy then keeps the
    episode prompt instead of the per-stage pick/place sentence.
    """
    cfg = (config or {}).get("subtask") or {}
    return bool(cfg.get("pass_to_policy", True))


class SubtaskManager:
    """Schedule subtasks across action patterns over a single TaskState."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        advance_on_return_to: StageName = FREE_MOVE_STAGE,
        completion_stages: tuple[StageName, ...] = DEFAULT_COMPLETION_STAGES,
        completion_progress: float | None = None,
        completion_frames: int = 1,
        on_advance: Any | None = None,
    ) -> None:
        self.enabled = enabled
        self.advance_on_return_to = advance_on_return_to
        self.completion_stages = tuple(completion_stages)
        self.completion_progress = completion_progress
        self.completion_frames = completion_frames
        if completion_progress is not None and not 0 <= completion_progress <= 1:
            raise ValueError("subtask.completion_progress must be between 0 and 1")
        if completion_frames < 1:
            raise ValueError("subtask.completion_frames must be positive")
        self.on_advance = on_advance
        self.reset()

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        *,
        on_advance: Any | None = None,
    ) -> "SubtaskManager":
        cfg = config.get("subtask", {}) or {}
        completion = cfg.get("completion_stages")
        if isinstance(completion, str):
            completion = (completion,)
        elif isinstance(completion, (list, tuple)) and completion:
            completion = tuple(str(item) for item in completion)
        else:
            completion = DEFAULT_COMPLETION_STAGES
        return cls(
            enabled=bool(cfg.get("enabled", True)),
            advance_on_return_to=str(cfg.get("advance_on_return_to") or FREE_MOVE_STAGE),
            completion_stages=completion,
            completion_progress=cfg.get("completion_progress"),
            completion_frames=int(cfg.get("completion_frames", 1)),
            on_advance=on_advance,
        )

    def reset(self) -> None:
        self._prev_stage: StageName | None = None
        self._clear_completion()
        self._planned = False
        self.placing = False

    def complete_action(self, task_state: TaskState, *, single=False) -> None:
        """A single action consumes its target. A grasp retains it for placement."""
        if self.placing or single:
            self._advance(task_state, transferred=self.placing)
            self.placing = False
        else:
            self.placing = True

    # --- subtask views over the task memory -------------------------------

    @staticmethod
    def subtasks(task_state: TaskState) -> list[Subtask]:
        return [
            Subtask(
                index=i,
                label=label,
                category=task_state.target_categories[i] if i < len(task_state.target_categories) else None,
                placement=task_state.target_placements[i] if i < len(task_state.target_placements) else None,
            )
            for i, label in enumerate(task_state.target_labels)
        ]

    @staticmethod
    def current_subtask(task_state: TaskState | None) -> Subtask | None:
        if task_state is None:
            return None
        idx = task_state.progress_idx
        if not (0 <= idx < len(task_state.target_labels)):
            return None
        return Subtask(
            index=idx,
            label=task_state.target_labels[idx],
            category=task_state.target_categories[idx] if idx < len(task_state.target_categories) else None,
            placement=task_state.target_placements[idx] if idx < len(task_state.target_placements) else None,
        )

    # --- scheduling --------------------------------------------------------

    def _clear_completion(self) -> None:
        self._completion_count = 0
        self._completion_ready = False

    def _observe_contact(self, decision: StageDecision) -> None:
        """Latch evidence until confirmed exit. Ignore inactive progress heads."""
        if self._completion_ready:
            return
        if self.completion_progress is not None and not (
            decision.raw_stage_id == decision.stage_id
            and decision.progress is not None
            and decision.progress >= self.completion_progress
        ):
            self._completion_count = 0
            return
        self._completion_count += 1
        self._completion_ready = self._completion_count >= self.completion_frames

    def observe(
        self,
        *,
        decision: StageDecision,
        task_state: TaskState | None,
        execution_failed: bool = False,
        completed: bool = False,
        grounding_lost: bool = False,
    ) -> bool:
        """Update the active subtask from the confirmed pattern. Returns True if advanced."""
        if not self.enabled or task_state is None or not task_state.target_labels:
            return False

        # Ensure the first subtask has a planned target/placement before any move.
        if not self._planned:
            if task_state.target_block_id is None and task_state.target_placement_id is None:
                self._plan(task_state)
            self._planned = True

        stage = decision.confirmed_stage
        previous = self._prev_stage
        self._prev_stage = stage
        if execution_failed or completed:
            self._clear_completion()
            return completed and not execution_failed and self._advance(task_state)

        if stage in self.completion_stages:
            # Without a threshold retain the original contact-entry semantics.
            if stage != previous or self.completion_progress is not None or self.completion_frames > 1:
                self._observe_contact(decision)
            return False

        # A placement can lead directly into pre_contact of the next object.
        # A forced route switch alone does not provide placement evidence.
        if previous not in self.completion_stages:
            return False
        advance = self._completion_ready and not grounding_lost
        self._clear_completion()
        return advance and self._advance(task_state)

    def finalize(self, task_state: TaskState | None) -> bool:
        """Only legacy dataset profiles can flush a placement without an exit."""
        if not self.enabled or task_state is None or not task_state.target_labels:
            return False
        if self.completion_progress is not None or not self._completion_ready:
            return False
        self._clear_completion()
        return self._advance(task_state)

    def _advance(self, task_state: "TaskState", *, transferred=True) -> bool:
        from hint.tasks.operations import is_task_complete

        if is_task_complete(task_state):
            return False
        before = self.current_subtask(task_state)
        if self.on_advance is not None:
            self.on_advance(task_state)
        block_id = task_state.target_block_id
        if transferred and block_id is not None:
            if block_id not in task_state.picked_block_ids:
                task_state.picked_block_ids.append(block_id)
            if block_id not in task_state.placed_block_ids:
                task_state.placed_block_ids.append(block_id)
        task_state.progress_idx += 1
        self._plan(task_state)
        after = self.current_subtask(task_state)
        _logger.info(
            "[subtask] complete: %s -> %s",
            before.description if before else "none",
            after.description if after else "task complete",
        )
        return True

    @staticmethod
    def _plan(task_state: "TaskState") -> None:
        if task_state.metadata.get("subtask_source") == "online_vlm":
            return  # Only advance the cursor through the VLM's plan.
        from hint.tasks.operations import plan_next_target

        task_state.target_block_id, task_state.target_placement_id = plan_next_target(task_state)
