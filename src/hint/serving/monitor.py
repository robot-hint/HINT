"""Shared wire representation of the last committed monitoring decision."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from hint.core.contracts import Event, ReasoningRequest
from hint.runtime.pipeline import MonitorUpdate, StageAwareStepResult


class MonitorStatus(BaseModel):
    episode_id: str | None = None
    intent_version: int | None = None
    route_version: int | None = None
    stale: bool = False
    route_key: str | None = Field(default=None, description="Compare within an episode to detect a committed route change.")
    progress_scope: Literal["subtask", "stage"] | None = None
    progress: float | None = None
    cameras: list[str] = Field(default_factory=list)
    instruction: str | None = Field(default=None, description="Current policy instruction for the active target.")
    prompt: str | None = None
    pass_instruction_to_policy: bool = Field(
        default=True, description="Use instruction when available. If false, keep the episode prompt."
    )
    task_status: Literal["active", "completed", "reviewing", "blocked"] | None = None
    policy_ready: bool | None = None
    raw_subtask: bool = False
    verified_transfers: int | None = None
    retry_count: int | None = None
    needs_reasoning: bool = False
    reasoning_request: ReasoningRequest | None = None
    epoch: int = 0
    stage: str | None = None
    stage_id: int | None = None


class MonitorResponse(MonitorStatus):
    monitor_ms: float | None = None
    # The observation refers to the action scored before any transition.
    observed_action: str | None = None
    visual_progress: float | None = None
    visual_success: float | None = None
    visual_failure: float | None = None
    motion_available: bool | None = None
    event: Event = Event.CONTINUE
    stage_changed: bool = False


def monitor_fields(result: MonitorUpdate | StageAwareStepResult) -> dict:
    decision = result.decision
    meta = result.metadata
    version = meta.get("intent_version")
    stage_id = decision.stage_id or None
    cameras = result.output_cameras if result.output_cameras is not None else decision.route.cameras
    if isinstance(result, MonitorUpdate):
        needs_reasoning = result.needs_reasoning
        epoch = result.epoch
    else:
        needs_reasoning = meta.get("needs_reasoning", False)
        epoch = meta.get("epoch", 0)
    # Re-grounding increments epoch. It must never invalidate another action chunk.
    key = f"{version}/{stage_id or 'action'}/{'/'.join(cameras)}" if cameras or result.instruction else "idle"
    if not cameras and meta.get("task_status"):
        key = meta["task_status"] + ("/due" if needs_reasoning else "")
    return dict(
        route_version=meta.get("route_version"), stale=meta.get("stale", False),
        task_status=meta.get("task_status"), policy_ready=meta.get("policy_ready"),
        raw_subtask=meta.get("raw_subtask", False),
        verified_transfers=meta.get("verified_transfers"), retry_count=meta.get("retry_count"),
        episode_id=meta.get("episode_id"), intent_version=version, route_key=key,
        progress_scope="stage" if stage_id else "subtask", progress=decision.progress,
        cameras=list(cameras), instruction=result.instruction or None, prompt=result.prompt or None,
        pass_instruction_to_policy=bool(meta.get("pass_instruction_to_policy", True)),
        needs_reasoning=needs_reasoning, reasoning_request=meta.get("reasoning_request"),
        epoch=epoch, stage_id=stage_id,
        stage=decision.confirmed_stage if stage_id else None,
    )


def monitor_response(result: MonitorUpdate | StageAwareStepResult) -> MonitorResponse:
    fields = monitor_fields(result)
    if fields["stage_id"] is None:
        # For action monitoring the route key identifies the active intent and camera.
        fields["stage"] = fields["route_key"]
    return MonitorResponse(
        **fields, stage_changed=result.decision.stage_changed, monitor_ms=result.metadata.get("monitor_ms"),
        event=result.event if isinstance(result, MonitorUpdate) else Event.CONTINUE,
        observed_action=result.metadata.get("observed_action"),
        visual_progress=result.metadata.get("visual_progress"),
        visual_success=result.metadata.get("visual_success"),
        visual_failure=result.metadata.get("visual_failure"),
        motion_available=result.metadata.get("motion_available"),
    )
