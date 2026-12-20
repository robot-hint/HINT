"""Bind Slow's active transfer to an action without changing the policy text."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from hint.core.config_loader import deep_merge_mappings, fast_vlm_prompts
from hint.core.contracts import ActionSpec
from .subtasks import SINGLE_ACTION, resolve_subtask


class Completion(str, Enum):
    VISUAL = "visual"
    GRASP = "grasp"
    RELEASE = "release"
    CLOSE = "release_and_close"
    RETREAT = "release_and_retreat"
    ALIGN = "align_and_release"


@dataclass(frozen=True)
class ActionProfile:
    camera: str
    progress: str
    success: str
    completion: Completion = Completion.VISUAL
    failure: str = ""
    carrying: str = ""
    alignment: str = ""


class ActionCatalog:
    """Resolve prompt inheritance once per monitor, outside the frame loop."""

    def __init__(self, config):
        prompts = fast_vlm_prompts(config)
        fast = config["agents"]["fast"]
        overrides = fast.get("actions", {})
        self.names = (fast["action"],) if resolve_subtask(config) is SINGLE_ACTION else (
            prompts["pick_action"], prompts["place_action"],
        )
        self.visibility = prompts["camera_visibility"]
        self.profiles = {}
        for name, values in deep_merge_mappings(prompts["actions"], overrides).items():
            fields = dict(values)
            fields["completion"] = Completion(fields.get("completion", "visual"))
            self.profiles[name] = ActionProfile(**fields)
        for name in self.names:
            if name not in self.profiles:
                raise ValueError(f"Unknown monitor action {name!r}")

    def bind(self, instruction, *, placing=False, index=0, target="", destination=""):
        name = self.names[placing]
        return ActionSpec(index, name, instruction, target, destination, self.profiles[name].success)
