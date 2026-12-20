"""Thread-safe in-memory task state for the online HTTP service."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from uuid import uuid4

from hint.core.task_types import TaskState
from hint.core.contracts import SemanticIntent, GroundingSnapshot, IntentProposal
_task_state: TaskState | None = None
_session_vis_output_dir: Path | None = None
_task_state_lock = Lock()
_episode_id = uuid4().hex
_intent: SemanticIntent | None = None
_grounding: GroundingSnapshot | None = None


def clear_task_state() -> None:
    global _task_state, _session_vis_output_dir, _episode_id, _intent, _grounding
    with _task_state_lock:
        _task_state = None
        _session_vis_output_dir = None
        _episode_id = uuid4().hex
        _intent = None
        _grounding = None


def get_session_vis_output_dir() -> Path | None:
    with _task_state_lock:
        return _session_vis_output_dir


def get_task_state() -> TaskState | None:
    with _task_state_lock:
        return _task_state


def set_task_state(task_state: TaskState) -> None:
    global _task_state
    with _task_state_lock:
        _task_state = task_state


def set_session_vis_output_dir(output_dir: Path) -> None:
    global _session_vis_output_dir
    with _task_state_lock:
        _session_vis_output_dir = output_dir


def dump_task_state(task_state: TaskState | None) -> str:
    if task_state is None:
        return "null"
    return json.dumps(asdict(task_state), ensure_ascii=False, indent=2)


def session_identity() -> tuple[str, int]:
    with _task_state_lock:
        return _episode_id, _intent.version if _intent else 0


def commit_intent(task_state: TaskState, *, instruction: str, target: str) -> SemanticIntent:
    global _intent, _grounding
    with _task_state_lock:
        values = (task_state.progress_idx, instruction, target,
                  task_state.target_block_id, task_state.target_placement_id)
        previous = None if _intent is None else (
            _intent.subtask_index, _intent.instruction, _intent.target,
            _intent.target_id, _intent.placement_id)
        if values != previous:
            _intent = SemanticIntent((_intent.version + 1) if _intent else 1, *values)
            _grounding = None
        return _intent


def commit_grounding(snapshot: GroundingSnapshot) -> bool:
    """Reject late results from an old episode, intent, or observation."""
    global _grounding
    with _task_state_lock:
        if snapshot.episode_id != _episode_id or _intent is None or snapshot.intent_version != _intent.version:
            return False
        if _grounding is not None and snapshot.frame_id < _grounding.frame_id:
            return False
        _grounding = snapshot
        return True


def commit_proposal(proposal: IntentProposal, *, expected_episode: str, expected_version: int) -> bool:
    """Commit a semantic decision only against the context it was computed for."""
    global _intent, _grounding
    with _task_state_lock:
        version = _intent.version if _intent else 0
        if expected_episode != _episode_id or expected_version != version:
            return False
        state = _task_state
        if state is None:
            return False
        if not 0 <= proposal.subtask_index <= len(state.target_labels):
            raise ValueError("Slow agent returned an unknown subtask")
        if proposal.target_id is not None and proposal.target_id not in {obj.id for obj in state.blocks}:
            raise ValueError("Slow agent returned an unknown target")
        if proposal.placement_id is not None and proposal.placement_id not in {obj.id for obj in state.placements}:
            raise ValueError("Slow agent returned an unknown placement")
        state.progress_idx = proposal.subtask_index
        state.target_block_id = proposal.target_id
        state.target_placement_id = proposal.placement_id
        _intent = SemanticIntent(version + 1, proposal.subtask_index, proposal.instruction,
                                 proposal.target, proposal.target_id, proposal.placement_id)
        _grounding = None
        return True
