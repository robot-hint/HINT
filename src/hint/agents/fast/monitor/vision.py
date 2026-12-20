"""Score camera, progress and optional failure in one VLM prefill."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from hint.core.routing import ALL_CAMERAS, GLOBAL_CAMERA
from hint.tools.profiling import PROFILER
from hint.tools.vlm.backend import ChoiceScorer
from .actions import Completion


@dataclass(frozen=True)
class VisualEvidence:
    cameras: dict[str, float]
    progress: float
    success: float
    failure: float | None


def _resize(image, side, factor):
    scale = min(1., side / max(image.size))
    size = tuple(max(1, round(d * scale / factor)) * factor for d in image.size)
    return image.convert("RGB").resize(size, Image.Resampling.BILINEAR)


class VisualObserver:
    def __init__(self, config, model: ChoiceScorer, visibility):
        cfg = config["agents"]["fast"]
        self.model = model
        self.style = cfg["prompt"]
        self.visibility = visibility
        self.detect_failure = cfg.get("visual_failure", config.get("closed_loop", {}).get("enabled", False))
        self.sides = {n: cfg["global_side" if n == GLOBAL_CAMERA else "wrist_side"] for n in ALL_CAMERAS}
        processor = getattr(getattr(model, "processor", None), "image_processor", None)
        self.factor = getattr(processor, "patch_size", 16) * getattr(processor, "merge_size", 2)
        if self.style not in {"gripper", "visual", "visibility", "state", "history"}:
            raise ValueError(f"Unknown monitor prompt {self.style!r}")
        if min(self.sides.values()) <= 0:
            raise ValueError("Monitor image sizes must be positive")

    def _context(self, sample, action, profile, names, robot, camera, progress):
        order = ", ".join(f"{ALL_CAMERAS.index(n)}={n}" for n in names)
        context = f"Task: {action.instruction}. Camera order: {order}. "
        if action.target and action.target.casefold() not in action.instruction.casefold():
            context += f"Target: {action.target}. "
        if (profile.completion != Completion.GRASP and action.destination and action.destination != action.target
                and action.destination not in action.instruction):
            context += f"Destination: {action.destination}. "
        hint = sample.grounding
        if hint and hint.camera in names:
            context += f"Last target box in {hint.camera} (xyxy/1000): {list(hint.box)}. "
        if self.style in {"gripper", "state", "history"}:
            context += robot.hint
        if self.style == "history":
            status = {None: "unknown", True: "valid", False: "unconfirmed"}[sample.tracking_valid]
            if sample.global_lost or sample.wrist_lost:
                status = "lost"
            context += f" Previous view {camera}, track {status}, progress {progress:.2f}."
        return context

    def observe(self, sample, action, profile, robot, names, camera, progress):
        context = self._context(sample, action, profile, names, robot, camera, progress)
        rule = profile.camera
        if self.style == "visibility" and profile.completion != Completion.ALIGN:
            rule = self.visibility
        question = context + " Which camera should track the target? " + rule + (
            "\n0 = global\n1 = left wrist\n2 = right wrist\nAnswer with the camera number only."
        )
        questions = [(question, "".join(str(ALL_CAMERAS.index(n)) for n in names))]
        question = f"{context} How far along is this entire action? {profile.progress}, 9={action.success_condition}."
        detect = profile.failure and (self.detect_failure or profile.completion == Completion.VISUAL)
        if detect:
            question += f" X only for {profile.failure}. If unclear choose a digit."
        questions.append((question + " Reply with one " + ("symbol." if detect else "digit."),
                          "0123456789X" if detect else "0123456789"))
        frames = [_resize(sample.images[n], self.sides[n], self.factor) for n in names]
        with PROFILER.span("monitor/vlm"):
            answers = self.model.score_choices(frames, questions)
        scores = dict(zip(names, answers[0]))
        probs = answers[-1]
        return VisualEvidence(scores, float(np.dot(probs[:10], np.arange(10)) / 9),
                              float(probs[9]), float(probs[10]) if detect else None)
