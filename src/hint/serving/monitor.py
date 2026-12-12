"""Shared wire representation of the last committed monitoring decision."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from hint.core.contracts import Event, ReasoningRequest
from hint.runtime.pipeline import PatternUpdate, StageAwareStepResult


class MonitorStatus(BaseModel):
    episode_id: str | None = None
    intent_version: int | None = None
    route_key: str | None = Field(default=None, description="Compare within an episode to detect a committed route change.")
    progress_scope: Literal["subtask", "stage"] | None = None
    progress: float | None = None
    cameras: list[str] = Field(default_factory=list)
    instruction: str | None = Field(default=None, description="Current policy instruction for the active target.")
    prompt: str | None = None
    pass_instruction_to_policy: bool = Field(
        default=True, description="Use instruction when available. If false, keep the episode prompt."
    )
    needs_reasoning: bool = False
    reasoning_request: ReasoningRequest | None = None
    epoch: int = 0
    stage: str | None = None
    stage_id: int | None = None


class PatternResponse(MonitorStatus):
    monitor_ms: float | None = None
    event: Event = Event.CONTINUE
    stage_changed: bool = False


def monitor_fields(result: PatternUpdate | StageAwareStepResult) -> dict:
    decision = result.decision
    meta = result.metadata
    version = meta.get("intent_version")
    stage_id = decision.stage_id or None
    cameras = result.output_cameras if result.output_cameras is not None else decision.route.cameras
    if isinstance(result, PatternUpdate):
        needs_reasoning = result.needs_reasoning
        epoch = result.epoch
    else:
        needs_reasoning = meta.get("needs_reasoning", False)
        epoch = meta.get("epoch", 0)
    # Re-grounding increments epoch. It must never invalidate another action chunk.
    key = f"{version}/{stage_id or 'action'}/{'/'.join(cameras)}" if cameras or result.instruction else "idle"
    return dict(
        episode_id=meta.get("episode_id"), intent_version=version, route_key=key,
        progress_scope="stage" if stage_id else "subtask", progress=decision.progress,
        cameras=list(cameras), instruction=result.instruction or None, prompt=result.prompt or None,
        pass_instruction_to_policy=bool(meta.get("pass_instruction_to_policy", True)),
        needs_reasoning=needs_reasoning, reasoning_request=meta.get("reasoning_request"),
        epoch=epoch, stage_id=stage_id,
        stage=decision.confirmed_stage if stage_id else None,
    )


def pattern_response(result: PatternUpdate | StageAwareStepResult) -> PatternResponse:
    fields = monitor_fields(result)
    if fields["stage_id"] is None:
        # hint_to_agent.PatternMonitor skips even needs_reasoning on empty stage.
        # The old client only compares this opaque string for equality.
        fields["stage"] = fields["route_key"]
    return PatternResponse(
        **fields, stage_changed=result.decision.stage_changed, monitor_ms=result.metadata.get("monitor_ms"),
        event=result.event if isinstance(result, PatternUpdate) else Event.CONTINUE,
    )
