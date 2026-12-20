"""Stage-free action and camera monitoring."""
from __future__ import annotations

from dataclasses import replace
import time

from hint.core.contracts import Event
from hint.core.routing import ALL_CAMERAS, GLOBAL_CAMERA
from hint.tools.vlm.backend import get_vlm_backend
from .actions import ActionCatalog, Completion
from .decision import DecisionPolicy
from .piper import Piper
from .stability import Stability
from .types import MonitorInput, MonitorPrediction
from .vision import VisualObserver


class VLMMonitor:
    """One immutable action, one sensor snapshot and one model batch per tick."""

    def __init__(self, config, *, model=None, robot=None):
        cfg = config["agents"]["fast"]
        self.catalog = ActionCatalog(config)
        self.max_gap = cfg["max_gap_sec"]
        stability = Stability(cfg["stability_frames"], cfg["stability_sec"])
        if stability.frames < 1 or stability.seconds < 0 or self.max_gap <= 0:
            raise ValueError("Invalid monitor stability or maximum gap")
        self.robot = robot or Piper(cfg["robot"], stability)
        self.policy = DecisionPolicy(cfg, stability)
        self.vision = VisualObserver(config, model or get_vlm_backend(config, role="fast"), self.catalog.visibility)
        self.reset()

    def reset(self):
        self.action = None
        self.robot.reset()
        self.policy.reset()
        self.last_latency_s = None

    def _begin_frame(self, action, profile, now):
        if self.action != action:
            previous = None
            if self.action and self.policy.progress == 1.:
                previous = self.catalog.profiles[self.action.name].completion
            self.robot.begin(previous, profile.completion)
            self.policy.reset()
            self.action = action
            self.last_time = self.window_start = now
        if now < self.last_time:
            raise ValueError("Monitor timestamps must be monotonic")
        if now - self.last_time > self.max_gap:
            self.robot.interrupt()
            self.policy.interrupt()
            self.window_start = now
        self.last_time = now

    def predict(self, images, state, **kwargs):
        return self.update(MonitorInput(images, state, **kwargs))

    def update(self, sample: MonitorInput) -> MonitorPrediction:
        started = time.perf_counter()
        now = started if sample.now is None else sample.now
        names = [n for n in ALL_CAMERAS if sample.images.get(n) is not None]
        if not names:
            raise ValueError("Monitor needs at least one camera")
        action = sample.action or self.catalog.bind(
            sample.instruction, placing=sample.placing, index=sample.subtask_index,
            target=sample.active_target, destination=sample.destination,
        )
        profile = self.catalog.profiles[action.name]
        if not action.success_condition:
            action = replace(action, success_condition=profile.success)
        rule = profile.completion
        self._begin_frame(action, profile, now)
        robot = self.robot.observe(sample, profile, now, now - self.window_start, self.vision.style)
        policy = self.policy
        visual = self.vision.observe(
            sample, action, profile, robot, names, policy.camera, policy.progress,
        )
        camera = policy.route(sample, rule, robot, visual, now)
        event = policy.event(rule, robot, visual, now)
        progress = policy.update_progress(rule, robot, visual, event)
        if event == Event.EXECUTION_FAILED:
            self.reset()
            camera = GLOBAL_CAMERA if GLOBAL_CAMERA in names else camera
            progress = 0.
        self.last_latency_s = time.perf_counter() - started
        return MonitorPrediction(
            action=action, cameras=(camera,), progress=progress, progress_scope="subtask", event=event.value,
            open_wrist=robot.hand if robot.hand != GLOBAL_CAMERA else None,
            visual_progress=visual.progress, camera_scores=visual.cameras,
            visual_success=visual.success, visual_failure=visual.failure,
            empty_grasp=robot.failed,
            jaw_reopened=robot.released if sample.placing and robot.motion_available else None,
            motion_available=robot.motion_available if rule != Completion.VISUAL else None,
        )
