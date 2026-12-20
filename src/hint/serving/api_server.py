"""FastAPI service for combined and split HINT inference.

Run from project root::

    python -m hint.serving.api_server
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Literal

from hint.core.logging_setup import configure_project_logging

configure_project_logging()

import numpy as np
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from hint.agents.fast.monitor.subtasks import resolve_subtask
from hint.tools.detection.dino import DinoClient
from hint.runtime.reset_pipeline import run_reset_pipeline
from hint.runtime.session_state import get_task_state, session_identity
from hint.serving.policy import PiperPolicy
from hint.tools.profiling import PROFILER
from hint.core.task_types import TaskContext
from hint.runtime.frame_pipeline import run_frame_pipeline
from hint.runtime.pipeline import (
    StageAwareStepResult,
    get_runtime,
    reset_stage_aware_runtime,
    run_monitor_update,
    run_reasoning_update,
    run_render_update,
    run_stage_aware_frame_pipeline,
)
from hint.core.routing import MultiCameraFrame
from hint.core.config_loader import load_reasoning_config
from hint.core.runtime_options import injects_attention, joint_intent_enabled
from hint.tasks.operations import online_instruction
from hint.tasks.spec import online_task_spec
from hint.tools.vlm.backend import OnlineVLMError, is_model_ready, initialize_vlm_backend
from hint.runtime.background import RUNTIME_LOCK
from hint.serving.monitor import MonitorResponse, MonitorStatus, monitor_fields, monitor_response
from hint.interface.attention import (
    DEFAULT_MODEL_INPUT_RESOLUTION,
    normalize_model_input_resolution,
    resize_policy_image,
    resolve_output_resolution,
)
from hint.tasks.base import plan_from_prompt_enabled, requires_dino
from hint.tasks import get_task_handler

router = APIRouter()

# One ordered stream of votes. Reset, /infer, /step and /reason can also change
# monitor history, so take this before the tracker lock. /render never takes it.
MONITOR_LOCK = threading.Lock()


class _SkipMonitorAccessLog(logging.Filter):
    # /monitor is polled at ~15 Hz by the client monitor.
    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        return not (isinstance(args, tuple) and len(args) >= 3 and args[2] == "/monitor")


logging.getLogger("uvicorn.access").addFilter(_SkipMonitorAccessLog())

# Set in create_app when deploy.infer_mode == "background": a thread that tracks
# the active-stage camera off the dagger image bus between sparse /step calls.
_bg_tracker = None


class SemanticGroundingResponse(BaseModel):
    spatial_encoding: Literal["vit_patch_attention"] = "vit_patch_attention"
    attention_map: list[list[float]]
    grid_size: tuple[int, int]
    model_input_resolution: tuple[int, int]
    patch_size: tuple[int, int]
    model_bbox_xyxy: tuple[float, float, float, float] | None = None
    valid: bool
    source_size: tuple[int, int]
    grounding_method: str
    temporal_age: int = 0


class StepResponse(MonitorStatus):
    rendered_image: str = Field(
        ...,
        description="Base64 encoded image bytes, resized to visual_steering_interface.agent_output_resolution.",
    )
    rendered_images: dict[str, str] | None = Field(
        default=None,
        description=(
            "Optional per-camera base64 encoded PNG bytes for stage-aware multi-camera calls. "
            "Always resized to visual_steering_interface.agent_output_resolution before encode."
        ),
    )
    subtask: str | None = None
    tracker_valid: dict[str, bool] | None = None
    frame_id: int | None = None
    semantic_grounding: dict[str, SemanticGroundingResponse | None] | None = None
    semantic_intent_injection: str | None = Field(
        default=None,
        description=(
            "visual_steering_interface.mode. highlighting and both paint RGB; "
            "attention and both fill semantic_grounding; none keeps the resized "
            "image and returns an all-zero attention matrix."
        ),
    )


class InferResponse(MonitorStatus):
    actions: list[list[float]] = Field(default_factory=list)


class ReasonResponse(MonitorStatus):
    status: str = Field(default="ok")


class RenderResponse(MonitorStatus):
    rendered_image: str
    rendered_images: dict[str, str]
    semantic_grounding: dict[str, SemanticGroundingResponse | None] | None = None
    semantic_intent_injection: str | None = None
    timing_ms: dict[str, float] | None = None


class PlannedTransfer(BaseModel):
    instruction: str
    place_instruction: str
    object_to_pick: str
    destination: str
    pick_box: list[float] | None = None
    destination_box: list[float] | None = None


class ResetResponse(BaseModel):
    status: str = Field(default="ok")
    subtasks: list[PlannedTransfer] | None = Field(
        default=None, description="Joint plan with optional global xyxy boxes normalized to 0–1000."
    )


class HealthResponse(BaseModel):
    status: str = Field(default="ok")
    model_ready: bool
    dino_healthy: bool


def _load_image(file: UploadFile) -> Image.Image:
    try:
        payload = file.file.read()
        return Image.open(BytesIO(payload)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"invalid image payload: {exc}") from exc



def _parse_robot_state(robot_state: str) -> list[float]:
    try:
        payload = json.loads(robot_state)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"robot_state must be valid JSON: {exc}") from exc

    if not isinstance(payload, list):
        raise HTTPException(status_code=400, detail="robot_state must decode to a list")

    try:
        return [float(value) for value in payload]
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail=f"robot_state must contain numeric values: {exc}") from exc


def _parse_float_list(name: str, raw: str | None) -> list[float] | None:
    if raw is None or not raw.strip():
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"{name} must be valid JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise HTTPException(status_code=400, detail=f"{name} must decode to a list")
    try:
        return [float(value) for value in payload]
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{name} must contain numeric values: {exc}") from exc


def _resolve_low_dim(
    robot_state: list[float],
    effort: str | None,
    low_dim: str | None,
) -> list[float] | None:
    """Build the predictor's low_dim vector (state ++ effort).

    Preference order: explicit ``low_dim`` (already concatenated) > ``state ++
    effort`` > None (caller lets the predictor zero-pad effort).
    """
    parsed_low_dim = _parse_float_list("low_dim", low_dim)
    if parsed_low_dim is not None:
        return parsed_low_dim
    parsed_effort = _parse_float_list("effort", effort)
    if parsed_effort is not None:
        return list(robot_state) + parsed_effort
    return None


def _parse_low_dim_window(raw: str | None) -> list[list[float]] | None:
    """Deployment-sampled state and optional effort, oldest to newest.

    Neither monitor reconstructs sensor history from HTTP arrival times.
    Missing windows disable VLM velocity checks. The trained router pads
    its input with the current observation alone.
    """
    if raw is None or not raw.strip():
        return None
    try:
        rows = json.loads(raw)
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], list):
            raise ValueError
        width = len(rows[0])
        if width == 0 or any(not isinstance(row, list) or len(row) != width for row in rows):
            raise ValueError
        return [[float(x) for x in row] for row in rows]
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail="low_dim_window must be a numeric [T, D] array") from exc


def _parse_stage_payload(stage: str | None, stage_output: str | None) -> str | dict | None:
    if stage_output and stage_output.strip():
        try:
            payload = json.loads(stage_output)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"stage_output must be valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="stage_output must decode to an object")
        return payload
    if stage and stage.strip():
        return stage.strip()
    return None


def _resolve_episode_prompt(
    prompt: str | None,
    task_instruction: str | None,
) -> str | None:
    """Unify ``prompt`` / ``task_instruction`` form fields into one episode string.

    Accepted and stored for scene handlers that need an episode plan (e.g.
    peg_in_hole color/shape). Not interpreted by a system-wide prompt pipeline.
    """
    prompt_text = str(prompt or "").strip()
    instruction_text = str(task_instruction or "").strip()
    if prompt_text and instruction_text and prompt_text != instruction_text:
        raise HTTPException(
            status_code=400,
            detail="prompt conflicts with task_instruction",
        )
    return prompt_text or instruction_text or None


def _parse_task_context(
    raw_context: str | None,
    raw_instruction: str | None,
) -> TaskContext | None:
    instruction = str(raw_instruction or "").strip()
    payload: dict = {}
    if raw_context and raw_context.strip():
        try:
            parsed = json.loads(raw_context)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"task_context must be valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=400, detail="task_context must decode to an object")
        context_instruction = str(parsed.pop("instruction", "") or "").strip()
        if instruction and context_instruction and instruction != context_instruction:
            raise HTTPException(
                status_code=400,
                detail="task_context.instruction conflicts with task_instruction/prompt",
            )
        instruction = context_instruction or instruction
        payload = parsed
    if not instruction and not payload:
        return None
    if not instruction:
        raise HTTPException(status_code=400, detail="task context requires a non-empty instruction")
    return TaskContext(instruction=instruction, payload=payload, source="api")


# Wire format for /step rendered images. Frames are resized to output_resolution
# (default 224x224) before encode. PIL PNG encode of a 640x480 frame is
# ~46 ms; JPEG q95 is ~0.8 ms (≈60x faster) and the policy is trained on AV1-
# compressed (lossy) frames anyway, so JPEG is in-distribution. Override with
# REASONING_WIRE_FORMAT=PNG to restore lossless encoding.
_WIRE_FORMAT = os.getenv("REASONING_WIRE_FORMAT", "JPEG").upper()
_WIRE_QUALITY = int(os.getenv("REASONING_WIRE_QUALITY", "95"))


def _encode_image(image: Image.Image) -> str:
    buffer = BytesIO()
    if _WIRE_FORMAT in ("JPEG", "JPG"):
        image.save(buffer, format="JPEG", quality=_WIRE_QUALITY)
    else:
        image.save(buffer, format=_WIRE_FORMAT)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _step(**inputs) -> StageAwareStepResult:
    result = run_stage_aware_frame_pipeline(**inputs)
    if _bg_tracker is not None:
        _bg_tracker.notify_step(result.decision)
        cached, grounding = _bg_tracker.get_guidance(tuple(result.metadata["model_input_resolution"]))
        if cached:
            result.rendered_images = {**result.rendered_images, **cached}
            if injects_attention(result.metadata["semantic_intent_injection"]):
                result.semantic_grounding = grounding
    return result


@router.post("/infer", response_model=InferResponse, response_model_exclude_none=True)
@PROFILER.profile_frame
def infer_route(
    request: Request,
    global_image: UploadFile = File(...),
    left_wrist_image: UploadFile = File(...),
    right_wrist_image: UploadFile = File(...),
    low_dim_window: str = Form(...),
    prompt: str | None = Form(None),
    reset: bool = Form(False),
    stage_output: str | None = Form(None),
) -> InferResponse:
    """Run one synchronized observation through HINT and the Piper policy."""
    rows = _parse_low_dim_window(low_dim_window)
    if not rows or len(rows[0]) not in (14, 28) or not np.isfinite(rows).all():
        raise HTTPException(400, "low_dim_window must have finite shape [T, 14] or [T, 28]")
    state = rows[-1][:14]
    goal = _resolve_episode_prompt(prompt, None)
    if reset and not goal:
        raise HTTPException(400, "Provide the episode prompt with reset=true")
    payload = _parse_stage_payload(None, stage_output)
    frames = _camera_frame(global_image, left_wrist_image, right_wrist_image)
    with request.app.state.infer_lock:
        with MONITOR_LOCK, RUNTIME_LOCK:
            if reset:
                _reset(frames.images["global"], state, goal)
            runtime = get_runtime()
            if get_task_state() is None or (goal and goal != runtime.episode_prompt):
                raise HTTPException(409, "Start a new episode with reset=true and prompt")
            result = _step(
                frames=frames, robot_state=state, low_dim_window=rows,
                stage_payload=payload, model_input_resolution=DEFAULT_MODEL_INPUT_RESOLUTION,
            )
            response = InferResponse(**monitor_fields(result))
            use_subtask = response.pass_instruction_to_policy or response.raw_subtask
            instruction = response.instruction if use_subtask else runtime.episode_prompt
            if response.stale or response.policy_ready is False or not instruction:
                response.policy_ready = False
                return response
            url = runtime.config["deploy"]["policy_url"]

        # Allow a reset or route switch during policy inference, but discard its old chunk.
        try:
            actions = request.app.state.policy.infer(url, result, state, instruction)
        except Exception as exc:
            raise HTTPException(502, f"Piper policy inference failed: {exc}") from exc
        with runtime.decision_lock:
            response.stale = runtime is not get_runtime() or response.route_version != runtime.route_version
            response.policy_ready = not response.stale and bool(actions)
            if response.policy_ready:
                response.actions = actions
        return response


@router.post("/step", response_model=StepResponse)
@PROFILER.profile_frame
def step_route(
    image: UploadFile | None = File(None),
    global_image: UploadFile | None = File(None),
    left_wrist_image: UploadFile | None = File(None),
    right_wrist_image: UploadFile | None = File(None),
    robot_state: str = Form(...),
    stage: str | None = Form(None),
    stage_output: str | None = Form(None),
    effort: str | None = Form(None),
    low_dim: str | None = Form(None),
    low_dim_window: str | None = Form(None),
    prompt: str | None = Form(None),
    task_instruction: str | None = Form(None),
    frame_id: int | None = Form(None),
    model_input_resolution: str | None = Form(None),
) -> StepResponse:
    # Accept prompt/task_instruction for API compatibility, but do not feed them
    # into system-level grounding here. Episode plan is resolved at /reset and
    # kept on TaskState.task_context for scene handlers that need it.
    _resolve_episode_prompt(prompt, task_instruction)
    parsed_robot_state = _parse_robot_state(robot_state)
    resolved_low_dim = _resolve_low_dim(parsed_robot_state, effort, low_dim)
    resolved_low_dim_window = _parse_low_dim_window(low_dim_window)
    try:
        requested_model_input_resolution = (
            normalize_model_input_resolution(model_input_resolution)
            if model_input_resolution is not None
            else None
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    named_images = {
        "global": global_image,
        "left_wrist": left_wrist_image,
        "right_wrist": right_wrist_image,
    }
    if image is not None and not any(named_images.values()) and joint_intent_enabled(load_reasoning_config()):
        named_images["global"] = image
    if any(file is not None for file in named_images.values()):
        if named_images["global"] is None:
            raise HTTPException(status_code=400, detail="global_image is required for multi-camera /step")
        decoded_images = {
            camera: _load_image(file)
            for camera, file in named_images.items()
            if file is not None
        }
        # RUNTIME_LOCK serializes CUDA/tracker access with the background tracking
        # thread (no-op contention in sync mode where no thread runs).
        with MONITOR_LOCK, RUNTIME_LOCK:
            result = _step(
                frames=MultiCameraFrame(decoded_images),
                robot_state=parsed_robot_state,
                stage_payload=_parse_stage_payload(stage, stage_output),
                low_dim=resolved_low_dim,
                low_dim_window=resolved_low_dim_window,
                model_input_resolution=requested_model_input_resolution,
            )
        output_resolution = normalize_model_input_resolution(
            result.metadata.get("output_resolution")
            or result.metadata.get("model_input_resolution")
        )
        policy_images = {
            camera: resize_policy_image(rendered, output_resolution)
            for camera, rendered in result.rendered_images.items()
        }
        rendered_images = {
            camera: _encode_image(rendered)
            for camera, rendered in policy_images.items()
        }
        # Reuse the already-encoded global instead of encoding it a second time.
        global_b64 = rendered_images.get("global")
        if global_b64 is None:
            global_b64 = _encode_image(next(iter(policy_images.values())))
        return StepResponse(
            rendered_image=global_b64,
            rendered_images=rendered_images,
            **monitor_fields(result),
            subtask=result.metadata.get("subtask"),
            tracker_valid=result.tracker_valid,
            frame_id=frame_id,
            semantic_grounding=result.semantic_grounding,
            semantic_intent_injection=result.metadata.get("semantic_intent_injection"),
        )

    if image is None:
        raise HTTPException(status_code=400, detail="image or global_image must be provided")
    decoded_image = _load_image(image)
    rendered_image = run_frame_pipeline(decoded_image, parsed_robot_state)
    output_resolution = resolve_output_resolution(load_reasoning_config())
    policy_image = resize_policy_image(rendered_image, output_resolution)
    encoded_image = _encode_image(policy_image)
    return StepResponse(
        rendered_image=encoded_image
    )


def _camera_frame(
    global_image: UploadFile | None,
    left_wrist_image: UploadFile | None,
    right_wrist_image: UploadFile | None,
) -> MultiCameraFrame:
    named = {
        "global": global_image,
        "left_wrist": left_wrist_image,
        "right_wrist": right_wrist_image,
    }
    if global_image is None:
        raise HTTPException(status_code=400, detail="global_image is required")
    return MultiCameraFrame(
        {
            camera: _load_image(file)
            for camera, file in named.items()
            if file is not None
        }
    )


def _encode_rendered(result: StageAwareStepResult) -> RenderResponse:
    output_resolution = normalize_model_input_resolution(
        result.metadata.get("output_resolution") or result.metadata.get("model_input_resolution")
    )
    policy_images = {
        camera: resize_policy_image(rendered, output_resolution)
        for camera, rendered in result.rendered_images.items()
    }
    rendered_images = {camera: _encode_image(rendered) for camera, rendered in policy_images.items()}
    global_b64 = rendered_images.get("global") or _encode_image(next(iter(policy_images.values())))
    return RenderResponse(
        rendered_image=global_b64,
        rendered_images=rendered_images,
        **monitor_fields(result),
        semantic_grounding=result.semantic_grounding,
        semantic_intent_injection=result.metadata.get("semantic_intent_injection"),
    )


@router.post("/monitor", response_model=MonitorResponse)
def monitor_route(
    global_image: UploadFile | None = File(None),
    left_wrist_image: UploadFile | None = File(None),
    right_wrist_image: UploadFile | None = File(None),
    robot_state: str = Form(...),
    effort: str | None = Form(None),
    low_dim: str | None = Form(None),
    low_dim_window: str | None = Form(None),
    prompt: str | None = Form(None),
    task_instruction: str | None = Form(None),
    stage_output: str | None = Form(None),
    episode_id: str | None = Form(None),
) -> MonitorResponse:
    parsed_robot_state = _parse_robot_state(robot_state)
    frames = _camera_frame(global_image, left_wrist_image, right_wrist_image)
    with MONITOR_LOCK:
        if episode_id is not None and episode_id != session_identity()[0]:
            raise HTTPException(status_code=409, detail="Monitor observation belongs to a previous episode")
        result = run_monitor_update(
            stage_payload=_parse_stage_payload(None, stage_output),
            frames=frames,
            robot_state=parsed_robot_state,
            low_dim=_resolve_low_dim(parsed_robot_state, effort, low_dim),
            low_dim_window=_parse_low_dim_window(low_dim_window),
            task_instruction=_resolve_episode_prompt(prompt, task_instruction),
        )
        with get_runtime().decision_lock:
            return monitor_response(result)


@router.post("/reason", response_model=ReasonResponse)
def reason_route(
    global_image: UploadFile | None = File(None),
    left_wrist_image: UploadFile | None = File(None),
    right_wrist_image: UploadFile | None = File(None),
    robot_state: str = Form(...),
    episode_id: str | None = Form(None),
    route_version: int | None = Form(None),
) -> ReasonResponse:
    parsed_robot_state = _parse_robot_state(robot_state)
    frames = _camera_frame(global_image, left_wrist_image, right_wrist_image)
    with MONITOR_LOCK, RUNTIME_LOCK:
        if ((episode_id is not None and episode_id != session_identity()[0])
                or (route_version is not None and route_version != get_runtime().route_version)):
            raise HTTPException(status_code=409, detail="Reasoning request belongs to an obsolete route")
        try:
            monitor = run_reasoning_update(frames=frames, robot_state=parsed_robot_state)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return ReasonResponse(**monitor_fields(monitor))


@router.post("/render", response_model=RenderResponse)
def render_route(
    global_image: UploadFile | None = File(None),
    left_wrist_image: UploadFile | None = File(None),
    right_wrist_image: UploadFile | None = File(None),
    robot_state: str = Form(...),
    model_input_resolution: str | None = Form(None),
) -> RenderResponse:
    t_route = time.perf_counter()
    parsed_robot_state = _parse_robot_state(robot_state)
    frames = _camera_frame(global_image, left_wrist_image, right_wrist_image)
    decode_ms = (time.perf_counter() - t_route) * 1000.0
    try:
        requested = (
            normalize_model_input_resolution(model_input_resolution)
            if model_input_resolution is not None
            else None
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    t_wait = time.perf_counter()
    with RUNTIME_LOCK:
        t_locked = time.perf_counter()
        runtime = get_runtime()
        try:
            result = run_render_update(
                frames=frames,
                robot_state=parsed_robot_state,
                model_input_resolution=requested,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    t_encode = time.perf_counter()
    if result.metadata.get("stale"):
        response = RenderResponse(rendered_image="", rendered_images={}, **monitor_fields(result))
    else:
        response = _encode_rendered(result)
    # A switch or reset can also land while images are being encoded.
    with runtime.decision_lock:
        if runtime is not get_runtime() or response.route_version != runtime.route_version:
            response.stale = True
            response.policy_ready = False
    t_end = time.perf_counter()
    step_timing = result.metadata.get("timing_ms") or {}
    response.timing_ms = {
        "decode": decode_ms,
        "lock_wait": (t_locked - t_wait) * 1000.0,
        "sam2": float(step_timing.get("sam2", 0.0)),
        "paint": float(step_timing.get("paint", 0.0)),
        "encode": (t_end - t_encode) * 1000.0,
        "total": (t_end - t_route) * 1000.0,
    }
    _log_policy_frame(result)
    return response


def _log_policy_frame(result: StageAwareStepResult) -> None:
    decision = result.decision
    progress = "n/a" if decision.progress is None else f"{decision.progress:.3f}"
    routed = ",".join(
        f"{camera}:{'ok' if result.tracker_valid.get(camera) else 'lost'}"
        for camera in decision.route.cameras
    ) or "none"
    scope = f"stage={decision.confirmed_stage} (id={decision.stage_id})" if decision.stage_id else "subtask"
    print(
        f"[policy] {scope} "
        f"progress={progress} | prompt={result.prompt!r} | instruction={result.instruction!r} "
        f"| tracks={routed} status={result.metadata.get('task_status')} "
        f"ready={result.metadata.get('policy_ready')} reason={result.metadata.get('needs_reasoning')} "
        f"raw_subtask={result.metadata.get('raw_subtask', False)} retries={result.metadata.get('retry_count')}",
        flush=True,
    )


@router.post("/reset", response_model=ResetResponse, response_model_exclude_none=True)
def reset_route(
    image: UploadFile = File(...),
    robot_state: str = Form(...),
    prompt: str | None = Form(None),
    task_context: str | None = Form(None),
    task_instruction: str | None = Form(None),
) -> ResetResponse:
    decoded_image = _load_image(image)
    parsed_robot_state = _parse_robot_state(robot_state)
    episode_prompt = _resolve_episode_prompt(prompt, task_instruction)
    with MONITOR_LOCK, RUNTIME_LOCK:
        return _reset(decoded_image, parsed_robot_state, episode_prompt, task_context)


def _reset(decoded_image, parsed_robot_state, episode_prompt, task_context=None):
    config = load_reasoning_config()
    if joint_intent_enabled(config):
        resolved_context = _parse_task_context(task_context, episode_prompt)
        if resolved_context is None:
            spec = online_task_spec(config["task"]["name"])
            if not spec.settings.get("fixed_instruction") or not spec.instruction.strip():
                raise HTTPException(status_code=400, detail="Online planning requires an episode instruction")
    else:
        task_name = config["task"]["name"]
        use_prompt = plan_from_prompt_enabled(config, task_name=task_name)
        resolved_context = _parse_task_context(task_context, episode_prompt if use_prompt else None)
        resolver = getattr(get_task_handler(task_name, config), "resolve_task_context", None)
        if resolver:
            resolved_context = resolver(
                config=config, task_context=resolved_context, episode_prompt=episode_prompt,
            )
    reset_stage_aware_runtime()
    try:
        state = run_reset_pipeline(decoded_image, parsed_robot_state, task_context=resolved_context)
    except OnlineVLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    get_runtime().episode_prompt = episode_prompt or (resolved_context.instruction if resolved_context else None)
    if _bg_tracker is not None:
        _bg_tracker.reset()
    if joint_intent_enabled(config) and (seeds := state.metadata.get("global_seeds")) is not None:
        return ResetResponse(subtasks=[
            PlannedTransfer(
                instruction=online_instruction(state, i, "free_move"),
                place_instruction=online_instruction(state, i, "transport_contact"),
                object_to_pick=label,
                destination=state.target_placements[i],
                pick_box=(seeds[i]["object_to_pick"] or {}).get("box"),
                destination_box=(seeds[i]["destination"] or {}).get("box"),
            )
            for i, label in enumerate(state.target_labels)
        ])
    return ResetResponse()


@router.get("/deploy/stats")
def deploy_stats_route() -> dict:
    """Background tracker stats (empty dict in sync mode)."""
    if _bg_tracker is None:
        return {"infer_mode": "sync"}
    return {"infer_mode": "background", **_bg_tracker.stats()}


@router.get("/profiling/stats")
def profiling_stats_route() -> dict:
    """Return and persist the current per-stage /step latency report."""
    PROFILER.flush()
    return PROFILER.snapshot()


@router.get("/health", response_model=HealthResponse)
def health_route() -> HealthResponse:
    config = load_reasoning_config()
    dino_healthy = False
    if requires_dino(config):
        try:
            DinoClient(config).health_check()
            dino_healthy = True
        except Exception:
            pass

    return HealthResponse(
        status="ok",
        model_ready=is_model_ready(),
        dino_healthy=dino_healthy,
    )


def _maybe_start_background_tracker(config: dict) -> None:
    """Start the local_deploy SAM2 tracking thread when configured."""
    global _bg_tracker
    deploy_cfg = config.get("deploy", {})
    mode = str(deploy_cfg.get("infer_mode") or "sync").lower()
    img_url = str(deploy_cfg.get("img_url") or "")
    if mode not in ("background", "local", "local_deploy"):
        return
    if not img_url:
        logging.getLogger("reasoning_agent").warning(
            "[local_deploy] infer_mode=%s but deploy.img_url is empty; staying in sync mode", mode
        )
        return
    from hint.runtime.background import BackgroundTracker
    from hint.runtime.pipeline import _runtime

    _runtime.ensure_loaded()  # build tracker_manager/render_config before the loop runs
    _bg_tracker = BackgroundTracker(config)
    _bg_tracker.start()


def create_app(*, preload_models: bool = True) -> FastAPI:
    """构建 FastAPI 应用。preload_models=False 可用于仅测路由、不加载 Qwen。"""
    config = load_reasoning_config()
    PROFILER.configure(
        config,
        config_path=os.getenv("REASONING_AGENT_CONFIG"),
    )
    if preload_models:
        initialize_vlm_backend(config)
        subtask = resolve_subtask(config)
        if subtask is not None:
            subtask.warmup(config)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            app.state.policy.close()

    app = FastAPI(title="HINT", version="0.1.0", lifespan=lifespan)
    app.state.policy = PiperPolicy()
    app.state.infer_lock = threading.Lock()
    app.include_router(router)
    if preload_models:
        _maybe_start_background_tracker(config)
    return app


app = create_app()


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=False,
    )


if __name__ == "__main__":
    main()
