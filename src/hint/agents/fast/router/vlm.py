"""Compact-VLM monitoring backend using the same router prediction contract."""
from __future__ import annotations

import json

from hint.agents.fast.router.runtime.predictor import StagePrediction
from hint.agents.fast.router.runtime.registry import StageRegistry
from hint.core.contracts import Event
from hint.tools.vlm.backend import get_vlm_backend


class VLMStagePredictor:
    def __init__(self, config, *, model=None):
        self.registry = StageRegistry.from_config(config)
        self.model = model or get_vlm_backend(config, role="fast")
        self.max_new_tokens = int(config["agents"]["fast"].get("max_new_tokens", 256))
        self.reset()

    def reset(self):
        self.previous = None

    def predict(self, images, low_dim_vec, *, low_dim_window=None,
                instruction="", active_target=""):
        cameras = list(images)
        stages = {key: {"name": spec.name, "cameras": spec.cameras}
                  for key, spec in self.registry.specs.items()}
        state = low_dim_vec.tolist() if hasattr(low_dim_vec, "tolist") else low_dim_vec
        prompt = (
            "Monitor robot execution. Images are ordered as " + json.dumps(cameras) + ".\n"
            "Choose a stage from " + json.dumps(stages) + ".\n"
            f"Instruction: {instruction}\nCommitted target: {active_target}\n"
            f"Robot state: {json.dumps(state)}\nPrevious estimate: {self.previous}\n"
            'Return one JSON object with exactly these fields. Example for a robot before grasping:\n'
            '{"stage_id": 1, "confidence": 0.9, "progress": 0.0, "cameras": ["global"], "event": "continue"}\n'
            'The event field must be one of: "continue", "subtask_completed", '
            '"execution_failed", "grounding_lost". Never put a stage name such as free_move in event.\n'
            'Use "continue" unless you have evidence of completion, failure, or loss of the target. '
            "Progress is within the selected stage, between 0 and 1. "
            "Occlusion alone is grounding_lost, not execution_failed. Preserve target identity."
        )
        text = self.model.generate(list(images.values()), prompt, max_new_tokens=self.max_new_tokens)
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        result = json.loads(text)
        stage_id = int(result["stage_id"])
        self.registry.get(stage_id)
        selected = tuple(result["cameras"])
        if not set(selected) <= set(cameras):
            raise ValueError(f"Monitor selected unavailable cameras: {selected}")
        event = Event(result.get("event", "continue"))
        prediction = StagePrediction(stage_id=stage_id, confidence=float(result["confidence"]),
                                     progress=float(result["progress"]), cameras=selected, event=event.value)
        self.previous = prediction.to_payload()
        return prediction
