"""Fuse semantic and physical evidence. One clock debounces all transitions."""
from collections import deque
from statistics import median

from hint.core.contracts import Event
from hint.core.routing import GLOBAL_CAMERA
from .actions import Completion
from .stability import PendingSwitch, Stability
from .types import MonitorInput, RobotEvidence
from .vision import VisualEvidence


class DecisionPolicy:
    def __init__(self, cfg, stability: Stability):
        self.stability = stability
        self.completion_progress = cfg["completion_progress"]
        self.visual_confidence = cfg["visual_confidence"]
        self.wrist_confidence = cfg["wrist_confidence"]
        self.alignment_confidence = cfg["alignment_confidence"]
        self.reset()

    def reset(self):
        self.camera = GLOBAL_CAMERA
        self.occlusion_wrist = None
        self.progress = 0.
        self.interrupt()

    def interrupt(self):
        self.pending_camera = PendingSwitch()
        self.pending_event = PendingSwitch()
        self.recent = deque(maxlen=3)

    def _candidate(self, scores, rule, robot, lost):
        best = max(scores, key=scores.get)
        if rule not in (Completion.GRASP, Completion.VISUAL) and GLOBAL_CAMERA in scores:
            wrist = robot.carrying_wrist
            aligned = robot.adjusting and scores.get(wrist, 0.) >= self.alignment_confidence
            if wrist in scores and (robot.near_target or aligned or self.camera == wrist or lost):
                return wrist
            return GLOBAL_CAMERA
        if robot.hand not in (None, GLOBAL_CAMERA):
            self.occlusion_wrist = None
            if robot.hand in scores:
                return robot.hand
            return GLOBAL_CAMERA if GLOBAL_CAMERA in scores else best
        if lost:
            return max((n for n in scores if n != GLOBAL_CAMERA), key=scores.get, default=best)
        if self.occlusion_wrist in scores:
            return self.occlusion_wrist
        if robot.hand == GLOBAL_CAMERA and GLOBAL_CAMERA in scores and scores[best] < self.wrist_confidence:
            return GLOBAL_CAMERA
        return best

    def route(self, sample: MonitorInput, rule, robot: RobotEvidence, visual: VisualEvidence, now):
        scores = visual.cameras
        if sample.wrist_lost or self.occlusion_wrist not in scores:
            self.occlusion_wrist = None
        best = self._candidate(scores, rule, robot, sample.global_lost)
        candidate = best if best != self.camera else None
        confirmed = self.stability.confirm(self.pending_camera, candidate, now)
        if self.camera not in scores or confirmed:
            self.camera = best
            self.pending_camera.clear()
            if confirmed and sample.global_lost and robot.hand in (None, GLOBAL_CAMERA):
                self.occlusion_wrist = best
        return self.camera

    def event(self, rule, robot, visual, now):
        if robot.failed:
            return Event.EXECUTION_FAILED
        candidate = None
        if (visual.failure or 0.) > self.visual_confidence:
            candidate = Event.EXECUTION_FAILED
        elif rule == Completion.VISUAL:
            if visual.success >= self.visual_confidence:
                candidate = Event.SUBTASK_COMPLETED
        elif robot.compatible:
            # Use fresh progress. Published progress is monotonic and may be stale.
            threshold = self.completion_progress["supported" if robot.supported else "visual"]
            if visual.progress >= threshold:
                candidate = Event.SUBTASK_COMPLETED
        return candidate if self.stability.confirm(self.pending_event, candidate, now) else Event.CONTINUE

    def update_progress(self, rule, robot, visual, event):
        # Reserve the last digit for confirmed completion. A stationary idle
        # gripper cannot advance a physical action on visual evidence alone.
        self.recent.append(visual.progress)
        if event == Event.SUBTASK_COMPLETED:
            self.progress = 1.
        elif rule == Completion.VISUAL or robot.moving or robot.opened or robot.released:
            self.progress = max(self.progress, min(8 / 9, median(self.recent)))
        return self.progress
