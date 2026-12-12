"""Let the online VLM plan the episode and locate targets in routed views."""
from __future__ import annotations

import json
import logging
import re

from PIL import Image, ImageChops, ImageStat

from hint.agents.slow.semantic_grounder.online_vlm import ground_target
from hint.agents.slow.semantic_grounder.selection import GroundingSelection, select_normalized_box
from hint.core.contracts import Event, ReasoningRequest
from hint.core.routing import GLOBAL_CAMERA
from hint.core.task_types import TaskContext, TaskState
from hint.tasks.base import action_pattern_group
from hint.tasks.operations import current_visual_target, resolve_policy_instruction
from hint.tasks.spec import online_task_spec
from hint.tools.vlm.backend import OnlineVLMError, get_vlm_backend

_logger = logging.getLogger(__name__)
_PLANS = {
    "separate": 'Return [[object,destination], ...].',
    "first": 'Return [first_pick_box,[object,destination], ...]. Only box the first object.',
    "all": 'Return [[[object,destination],pick_box,destination_box], ...]. Use null for moving targets.',
}
_BOX = "Each box is [x1,y1,x2,y2] normalized 0–1000 over this image, or null if unclear."
_NEXT = """The previous action completed. Confirm the active pair in the current image.
Keep the planned order and the identity of any held object. Box only target_role.
Return only JSON [box,[object,destination]] using short names without articles."""


def _pair(value):
    # Accept previously recorded bracketed transfer commands as well.
    if isinstance(value, dict):
        value = [value.get("object_to_pick"), value.get("destination")]
    elif isinstance(value, str):
        value = re.findall(r"\[([^\[\]]+)\]", value)
    if not isinstance(value, list) or len(value) != 2 or not all(isinstance(v, str) and v.strip() for v in value):
        raise OnlineVLMError("Expected a subtask with object and destination names")
    return tuple(v.strip() for v in value)


def _unpack_steps(result, mode):
    if isinstance(result, dict) and mode == "separate":
        result = result.get("subtasks")
    if not isinstance(result, list) or not result:
        raise OnlineVLMError("Online VLM returned no subtasks")
    if mode == "all":
        if not all(isinstance(row, list) and len(row) == 3 for row in result):
            raise OnlineVLMError("Expected [pair, pick_box, destination_box] per subtask")
        return [(_pair(pair), pick, place) for pair, pick, place in result]
    box, pairs = (result[0], result[1:]) if mode == "first" else (None, result)
    if not pairs:
        raise OnlineVLMError("Online VLM returned no subtasks")
    return [(_pair(pair), box if i == 0 else None, None) for i, pair in enumerate(pairs)]


def _patch(image, bbox):
    return image.crop(bbox).resize((8, 8), Image.Resampling.BILINEAR).convert("RGB")


class OnlineVLMJoint:
    def __init__(self, config: dict, model=None):
        self.config = config
        self.model = model
        self.spec = online_task_spec(config["task"]["name"])
        self.rules = self.spec.online_vlm
        settings = config["agents"]["slow"]
        self.mode = settings.get("plan_grounding", "separate")
        if self.mode not in _PLANS:
            raise ValueError("plan_grounding must be separate, first or all")
        self.tokens = int(settings.get("max_new_tokens", 512))
        self.plan_tokens = int(settings.get("plan_max_new_tokens", 2048))
        self.retry_frames = max(1, int(settings.get("intent_retry_frames", 5)))
        self.max_area = float(config["grounding"].get("max_box_area_ratio", 1))
        self.key = (None, "")
        self.request = ReasoningRequest.GROUND
        self.localized = False
        self.failed = False

    def _ask(self, image, prompt: str, tokens: int | None = None):
        model = self.model or get_vlm_backend(self.config)
        return json.loads(model.generate([image], prompt, max_new_tokens=tokens or self.tokens))

    def plan(self, image, task_context: TaskContext) -> TaskState:
        """Persist the model's instructions in the episode state shared across requests."""
        if not task_context or not task_context.instruction.strip():
            raise ValueError("Online planning requires an episode instruction")
        prompt = " ".join((
            "Plan all transfers in order from this global image. Use short names without articles.",
            self.rules.get("plan", ""), "JSON only.", _PLANS[self.mode],
            "" if self.mode == "separate" else self.rules.get("ground", "") + " " + _BOX,
            "Goal:", task_context.instruction,
        ))
        try:
            steps = _unpack_steps(self._ask(image, prompt, self.plan_tokens), self.mode)
        except json.JSONDecodeError as exc:
            raise OnlineVLMError("Online VLM returned invalid plan JSON") from exc
        state = TaskState(
            task_name=self.spec.name, task_context=task_context, target_word=self.spec.name,
            target_labels=[pair[0] for pair, _, _ in steps],
            target_placements=[pair[1] for pair, _, _ in steps],
            metadata={"subtask_source": "online_vlm", "policy_free": self.spec.policy_free_phrase,
                      "policy_contact": self.spec.policy_contact_phrase},
        )
        if self.mode != "separate":
            state.metadata["global_seeds"] = [
                {"object_to_pick": self._seed(image, pick), "destination": self._seed(image, place)}
                for _, pick, place in steps
            ]
        return state

    def _plan_selection(self, image, box):
        try:
            return select_normalized_box(box, image.size, max_area=self.max_area, source="joint_plan")
        except ValueError:
            return None

    def _seed(self, image, box):
        selection = self._plan_selection(image, box)
        if selection:
            return {"box": box, "patch": _patch(image, selection.bbox_xyxy).tobytes().hex()}

    def _take_seed(self, image, task_state):
        # A reset image belongs to the global camera. Consume each seed once so
        # tracker loss always obtains a fresh detection.
        seeds = task_state.metadata.get("global_seeds")
        if not seeds:
            return None
        idx, role = self.key
        seed = seeds[idx].pop(role, None)
        if not seed:
            return None
        selection = self._plan_selection(image, seed["box"])
        if not selection:
            return None
        before = Image.frombytes("RGB", (8, 8), bytes.fromhex(seed["patch"]))
        current = _patch(image, selection.bbox_xyxy)
        if max(ImageStat.Stat(ImageChops.difference(before, current)).mean) <= 24:
            return selection

    def prepare(self, task_state, decision, event: Event) -> str:
        stage = decision.confirmed_stage
        role = "destination" if action_pattern_group(stage) == "contact" else "object_to_pick"
        key = (task_state.progress_idx, role)
        recovering = event in (Event.EXECUTION_FAILED, Event.GROUNDING_LOST)
        if recovering:
            task_state.metadata.pop("global_seeds", None)
        # /pattern can run several times before /reason gets a usable frame.
        # Keep a confirmed transition pending until its first routed acquisition.
        if key != self.key or recovering:
            self.key = key
            self.request = event.reasoning_request
            self.localized = False
            self.failed = event == Event.EXECUTION_FAILED
        return current_visual_target(task_state, stage)

    def _plan_and_ground(self, image, state, context):
        idx = state.progress_idx
        context["completed_objects"] = state.target_labels[:idx]
        context["pair"] = [state.target_labels[idx], state.target_placements[idx]]
        prompt = " ".join((_NEXT, self.rules.get("plan", ""), self.rules.get("ground", ""), _BOX))
        result = self._ask(image, prompt + "\nInput: " + json.dumps(context, ensure_ascii=False))
        if not isinstance(result, list) or len(result) != 2:
            raise OnlineVLMError("Expected one box and one subtask pair")
        box, pair = result
        label, destination = _pair(pair)
        if context["target_role"] == "object_to_pick":
            state.target_labels[idx] = label
        state.target_placements[idx] = destination
        return self._plan_selection(image, box)

    def ground(self, *, camera, image, decision, task_state, prompt) -> GroundingSelection:
        idx, role = self.key
        context = {
            "goal": task_state.task_context.instruction,
            "subtask": resolve_policy_instruction(stage_name=decision.confirmed_stage, task_state=task_state),
            "subtask_index": idx, "target_role": role, "target": prompt,
            "camera": camera, "stage": decision.confirmed_stage,
            "execution_failed": self.failed,
        }
        try:
            if self.request == ReasoningRequest.PLAN_AND_GROUND:
                # One semantic decision per switch. Even a missing box only needs
                # spatial retries, and the reset prediction is now obsolete.
                self.request = ReasoningRequest.GROUND
                if seeds := task_state.metadata.get("global_seeds"):
                    seeds[idx].clear()
                selection = self._plan_and_ground(image, task_state, context)
            else:
                selection = self._take_seed(image, task_state) if camera == GLOBAL_CAMERA else None
                if not selection:
                    selection = ground_target(image, context, ask=self._ask,
                                              max_area=self.max_area, localized=self.localized,
                                              rules=self.rules.get("ground", ""))
            if selection:
                self.localized = True
                self.failed = False
                return selection
        except (ValueError, OnlineVLMError) as exc:
            _logger.warning("Online grounding failed for %s: %s", camera, exc)
        return GroundingSelection(None, "joint_missing")
