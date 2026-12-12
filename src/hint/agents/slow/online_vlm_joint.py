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
from hint.tasks.operations import current_visual_target
from hint.tools.vlm.backend import OnlineVLMError, get_vlm_backend

_logger = logging.getLogger(__name__)
_PLAN = """Use the global camera image and the user's goal to plan the entire manipulation task.
Infer the number and order of steps from the goal and scene. Use one step per object transfer,
including insertion. Keep picking and placing the same object together. Identify visible objects
by distinctive color, shape and position. Each subtask is a self-contained robot instruction
naming the object and its destination. Preserve the language of the goal.
Return only JSON {"subtasks":[{"subtask":"...", "object_to_pick":"...", "destination":"..."}]}.
Goal: """
_JOINT = (
    "Plan the whole manipulation from this global image. Return only compact JSON. "
    "One short standalone command per transfer in the goal language. In each command "
    "enclose the pick object and destination in square brackets, once each in that order. "
    "Include distinguishing colors, shapes and positions. For spelling include letter, "
    "color and row position. {}Boxes are [x1,y1,x2,y2] normalized 0–1000, excluding "
    "holders. Use null if unclear. Goal: "
)
_PLANS = {
    "separate": _PLAN,
    "first": _JOINT.format(
        'Return [box,"Put [object] in [destination].",...]. Start with the tight box '
        'of the FIRST pick object only, then all commands. '
    ),
    "all": _JOINT.format(
        'Return one row per transfer: [["Put [object] in [destination].",pick_box,destination_box],...]. '
        'Box only currently visible stationary targets. Use null if a target must move '
        'before it becomes the destination. '
    ),
}
_NEXT = """The previous action is complete. Decide the active subtask using the goal, draft
instruction and current camera image. Keep the transfer order. For destination, the object
is already held. Specify where to place it. For object_to_pick, identify the next object.
Return only JSON [box,"Place [object] into [destination]."] with exactly one command in
the goal language. Mark both targets in brackets, object first. Box only the requested
target_role in this image, excluding holders. Use tight [x1,y1,x2,y2] normalized 0–1000,
or null for the box if the target is unclear.
Input: """


def _parse_command(command):
    targets = re.findall(r"\[([^\[\]]+)\]", command) if isinstance(command, str) else []
    if len(targets) != 2 or not all(t.strip() for t in targets):
        raise OnlineVLMError("Expected two bracketed targets in the subtask instruction")
    return dict(subtask=command.replace("[", "").replace("]", "").strip(),
                object_to_pick=targets[0].strip(), destination=targets[1].strip())


def _unpack_steps(result, mode):
    if mode == "separate":
        return result.get("subtasks") if isinstance(result, dict) else None
    if not isinstance(result, list) or not result:
        return None
    if mode == "first":
        box, *commands = result
        result = [[cmd, box if i == 0 else None, None] for i, cmd in enumerate(commands)]
    steps = []
    for row in result:
        if not isinstance(row, list) or len(row) != 3:
            raise OnlineVLMError("Expected [instruction, pick_box, destination_box] for every subtask")
        command, pick, place = row
        steps.append(dict(_parse_command(command), pick_box=pick, destination_box=place))
    return steps


def _patch(image, bbox):
    return image.crop(bbox).resize((8, 8), Image.Resampling.BILINEAR).convert("RGB")


class OnlineVLMJoint:
    def __init__(self, config: dict, model=None):
        self.config = config
        self.model = model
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
        try:
            result = self._ask(image, _PLANS[self.mode] + task_context.instruction, self.plan_tokens)
        except json.JSONDecodeError as exc:
            raise OnlineVLMError("Online VLM returned invalid plan JSON") from exc
        steps = _unpack_steps(result, self.mode)
        if not isinstance(steps, list) or not steps:
            raise OnlineVLMError("Online VLM returned no subtasks")
        fields = ("subtask", "object_to_pick", "destination")
        for step in steps:
            if not isinstance(step, dict) or not all(isinstance(step.get(k), str) and step[k].strip() for k in fields):
                raise OnlineVLMError("Each model subtask needs a description, object_to_pick and destination")
        metadata = {"subtask_source": "online_vlm",
                    "model_subtasks": [step["subtask"].strip() for step in steps]}
        if self.mode != "separate":
            metadata["global_seeds"] = [
                {role: self._seed(image, step[field]) for role, field in
                 (("object_to_pick", "pick_box"), ("destination", "destination_box"))}
                for step in steps
            ]
        name = self.config["task"]["name"]
        return TaskState(
            task_name=name, task_context=task_context, target_word=name,
            target_labels=[step["object_to_pick"].strip() for step in steps],
            target_placements=[step["destination"].strip() for step in steps],
            metadata=metadata,
        )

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
        steps = state.metadata["model_subtasks"]
        context["completed_transfers"] = steps[:idx]
        result = self._ask(image, _NEXT + json.dumps(context, ensure_ascii=False))
        if not isinstance(result, list) or len(result) != 2:
            raise OnlineVLMError("Expected one box and one subtask instruction")
        box, command = result
        step = _parse_command(command)
        steps[idx] = step["subtask"]
        state.target_labels[idx] = step["object_to_pick"]
        state.target_placements[idx] = step["destination"]
        return self._plan_selection(image, box)

    def ground(self, *, camera, image, decision, task_state, prompt) -> GroundingSelection:
        idx, role = self.key
        context = {
            "goal": task_state.task_context.instruction,
            "subtask": task_state.metadata["model_subtasks"][idx],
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
                                              max_area=self.max_area, localized=self.localized)
            if selection:
                self.localized = True
                self.failed = False
                return selection
        except (ValueError, OnlineVLMError) as exc:
            _logger.warning("Online grounding failed for %s: %s", camera, exc)
        return GroundingSelection(None, "joint_missing")
