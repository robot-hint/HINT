"""Let the online VLM plan the episode and locate targets in routed views."""
from __future__ import annotations

import json
import logging
from time import perf_counter

from PIL import Image, ImageChops, ImageStat

from hint.agents.fast.monitor.subtasks import PICK_PLACE, SINGLE_ACTION, resolve_subtask
from hint.agents.slow.semantic_grounder.online_vlm import ground_target
from hint.agents.slow.semantic_grounder.selection import (
    GroundingSelection, seed_transport_from_reset, select_normalized_box,
)
from hint.agents.slow.task_manager.closed_loop import SceneReview, TaskLoop, destination_name
from hint.core.contracts import Event, ReasoningRequest
from hint.core.routing import ALL_CAMERAS, GLOBAL_CAMERA
from hint.core.vision.bbox import is_bbox_center_inside
from hint.core.vision.geometry import bbox_iou
from hint.core.task_types import TaskContext, TaskState
from hint.tasks.base import action_pattern_group
from hint.tasks.operations import current_visual_target, resolve_policy_instruction
from hint.tasks.spec import online_task_spec
from hint.tools.profiling import PROFILER
from hint.tools.vlm.backend import OnlineVLMError, get_vlm_backend

_logger = logging.getLogger(__name__)
_PLANS = {
    "separate": 'Return [[object,destination], ...].',
    "first": 'Return [[x1,y1,x2,y2],["object","destination"],...]. One box for the first pick, then all pairs.',
    "all": 'Return [[[object,destination],pick_box,destination_box], ...]. Use null for moving targets.',
    "scene": 'Return {"destinations":{"destination":box,...},"items":[["object","destination",pick_box],...]}. '
             'Box each destination once, even if unused. Use these exact destination names:',
}
_BOX = "Each box is [x1,y1,x2,y2] normalized 0–1000 over this image, or null if unclear."
_NEXT = """Previous action complete. Check only the active pair. Keep order and held identity.
Box target_role. Return JSON [box,[object,destination]] directly. Short names, no articles."""


def _pair(value):
    if not isinstance(value, list) or len(value) != 2 or not all(isinstance(v, str) and v.strip() for v in value):
        raise OnlineVLMError("Expected a subtask with object and destination names")
    return tuple(v.strip() for v in value)


def _unpack_steps(result, mode):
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


def _visible_pick(image, seed):
    """Recover a compact visible part of a partially occluded reset pick."""
    if not seed:
        return None
    box = select_normalized_box(seed["box"], image.size, max_area=1., source="joint_plan").bbox_xyxy
    before = Image.frombytes("RGB", (8, 8), bytes.fromhex(seed["patch"]))
    delta = ImageChops.difference(before, _patch(image, box))
    match = Image.new("L", delta.size)
    match.putdata([int(max(pixel) <= 24) for pixel in delta.getdata()])
    count = sum(match.getdata())
    if count < 16:  # At least one quarter of the reset patch must remain visible.
        return None
    left, top, right, bottom = match.getbbox()
    if count < .6 * (right - left) * (bottom - top):
        return None  # Scattered background matches cannot seed a tracker.
    x, y, x2, y2 = box
    dx, dy = (x2 - x) / 8, (y2 - y) / 8
    return GroundingSelection((x + left * dx, y + top * dy, x + right * dx, y + bottom * dy),
                              "joint_visible_pick")


class OnlineVLMJoint:
    def __init__(self, config: dict, model=None):
        self.config = config
        self.model = model
        self.spec = online_task_spec(config["task"]["name"])
        self.rules = self.spec.online_vlm
        settings = config["agents"]["slow"]
        loop = config.get("closed_loop", {})
        self.loop = TaskLoop(loop) if loop.get("enabled") else None
        subtask = resolve_subtask(config)
        self.single_action = config["agents"]["fast"]["action"] if subtask is SINGLE_ACTION else None
        if self.loop and subtask not in (PICK_PLACE, SINGLE_ACTION):
            raise ValueError("closed_loop requires the pick_place or single_action monitor")
        self.mode = settings.get("plan_grounding", "separate")
        if self.mode not in _PLANS:
            raise ValueError(f"plan_grounding must be one of {tuple(_PLANS)}")
        self.plan_format = _PLANS[self.mode]
        self.global_only = config.get("tracker", {}).get("global_only", False)
        if not isinstance(self.global_only, bool):
            raise ValueError("tracker.global_only must be a boolean")
        if self.mode == "scene":
            names = self.spec.subtasks.placement_by_category.values()
            self.destinations = sorted({destination_name(name) for name in names})
            if not self.destinations:
                raise ValueError("scene grounding requires context.place_by in the task spec")
            self.plan_format += " " + json.dumps(self.destinations) + "."
        self.inherit_plan = config.get("subtask", {}).get("inherit_reset_plan", False)
        if not isinstance(self.inherit_plan, bool):
            raise ValueError("subtask.inherit_reset_plan must be a boolean")
        self.fixed_destinations = (
            self.global_only and self.mode == "scene" and self.inherit_plan
            and bool(seed_transport_from_reset(config))
        )
        self.tokens = int(settings.get("max_new_tokens", 512))
        self.plan_tokens = int(settings.get("plan_max_new_tokens", 2048))
        self.retry_frames = max(1, int(settings.get("intent_retry_frames", 5)))
        self.max_area = float(config["grounding"].get("max_box_area_ratio", 1))
        self.wrist_max_area = float(config["grounding"].get("wrist_max_box_area_ratio", self.max_area))
        if not 0 < self.wrist_max_area <= 1:
            raise ValueError("wrist_max_box_area_ratio must be in (0, 1]")
        self.key = (None, "")
        self.request = ReasoningRequest.GROUND
        self.localized = False
        self.failed = False

    def _ask(self, images, prompt, *, operation="ground", tokens=None):
        model = self.model or get_vlm_backend(self.config)
        start = perf_counter()
        try:
            text = model.generate(images, prompt, max_new_tokens=tokens or self.tokens).strip()
            if text.startswith("```json") and text.endswith("```"):
                text = text[7:-3]
            return json.loads(text)
        finally:
            elapsed_ms = (perf_counter() - start) * 1000
            PROFILER.observe(f"slow/{operation}", elapsed_ms)
            _logger.info("[online_vlm] task=%s op=%s elapsed_ms=%.0f images=%d prompt_chars=%d",
                         self.spec.name, operation, elapsed_ms, len(images), len(prompt))

    def plan(self, image, task_context: TaskContext | None) -> TaskState:
        """Persist the model's instructions in the episode state shared across requests."""
        # Keep episode examples out of reset, subsequent grounding and review.
        if self.spec.settings.get("fixed_instruction"):
            task_context = TaskContext(instruction=self.spec.instruction, source="task")
        if not task_context or not task_context.instruction.strip():
            raise ValueError("Online planning requires an episode instruction")
        operation = f"{self.single_action} actions" if self.single_action else "transfers"
        prompt = " ".join((
            f"Plan all {operation} in order from this global image. Use short names without articles.",
            self.rules.get("plan", ""), "JSON only.", self.plan_format,
            "" if self.mode == "separate" else self.rules.get("ground", "") + " " + _BOX,
            "Goal:", task_context.instruction,
        ))
        try:
            if self.loop:
                prompt += " Only include unfinished work. If the goal is already satisfied, return []."
            raw = self._ask([image], prompt, operation="reset", tokens=self.plan_tokens)
        except json.JSONDecodeError as exc:
            raise OnlineVLMError("Online VLM returned invalid plan JSON") from exc
        if self.loop and raw == []:
            steps = []
        elif self.mode == "scene":
            steps = self._scene_steps(image, raw)
        else:
            steps = [
                (pair, self._seed(image, pick), self._seed(image, place))
                for pair, pick, place in _unpack_steps(raw, self.mode)
            ]
        state = TaskState(
            task_name=self.spec.name, task_context=task_context, target_word=self.spec.name,
            target_labels=[pair[0] for pair, _, _ in steps],
            target_placements=[pair[1] for pair, _, _ in steps],
            metadata={"subtask_source": "online_vlm", "policy_free": self.spec.policy_free_phrase,
                      "policy_contact": self.spec.policy_contact_phrase},
        )
        if self.mode == "scene" and self.inherit_plan:
            # Keep container geometry after the consumable Place seeds expire.
            state.metadata["container_boxes"] = [list(box) for box in {
                tuple(place["box"]) for _, _, place in steps if place
            }]
        if self.mode != "separate":
            state.metadata["global_seeds"] = [
                {"object_to_pick": pick, "destination": place} for _, pick, place in steps
            ]
        return state

    def _scene_steps(self, image, result):
        """Bind each item to a shared container seed before ordering the transfers."""
        items = result.get("items") if isinstance(result, dict) else None
        if not isinstance(items, list) or not items:
            raise OnlineVLMError("Expected a scene with a non-empty items list")
        boxes = result.get("destinations", {})
        if not isinstance(boxes, dict):
            raise OnlineVLMError("Expected destination boxes keyed by name")
        boxes = {destination_name(name): box for name, box in boxes.items()}
        places = {name: self._seed(image, boxes.get(name)) for name in self.destinations}
        if self.fixed_destinations:
            for name, seed in places.items():
                if not seed:
                    _logger.warning("No reset box for %s. Place will use raw images for this container.", name)
        steps = []
        for row in items:
            if not isinstance(row, list) or len(row) != 3:
                raise OnlineVLMError("Expected [object, destination, pick_box] per item")
            label, destination = _pair(row[:2])
            destination = destination_name(destination)
            if destination not in places:
                raise OnlineVLMError(f"Unknown destination: {destination}")
            # A recognizable head noun can contradict the generated destination.
            # Keep the model's decision for unfamiliar objects.
            noun = label.lower().replace("_", " ").split()[-1]
            for category, nouns in self.spec.settings.get("category_nouns", {}).items():
                if noun in nouns:
                    expected = destination_name(self.spec.subtasks.placement_by_category[category])
                    if expected != destination:
                        _logger.warning("Corrected placement for %s: %s -> %s", label, destination, expected)
                        destination = expected
                    break
            steps.append(((label, destination), self._seed(image, row[2]), places[destination]))

        if self.spec.subtasks.order == "left_to_right":
            # Leave unlocated items in their proposed slots for fresh grounding.
            slots = [i for i, (_, pick, _) in enumerate(steps) if pick]

            def center_x(step):
                x1, _, x2, _ = step[1]["box"]
                return (x1 + x2) / 2

            ordered = sorted((steps[i] for i in slots), key=center_x)
            tolerance = 1000 * float(self.spec.settings.get("center_tolerance", 0))
            start = 0
            while tolerance > 0 and start < len(ordered):
                end = start + 1
                while end < len(ordered) and center_x(ordered[end]) - center_x(ordered[start]) <= tolerance:
                    end += 1
                ordered[start:end] = sorted(ordered[start:end], key=lambda step: (
                    step[1]["box"][0], -step[1]["box"][2],
                ))
                start = end
            for i, step in zip(slots, ordered):
                steps[i] = step
        return steps

    def relocate(self, images, instruction, target, preferred):
        """One slow call for all available views. Never change the semantic intent."""
        names = [name for name in ALL_CAMERAS if name in images]
        prompt = " ".join((
            "Locate the exact target independently in each simultaneous view.",
            "Images in order:", json.dumps(names), "Action:", instruction, "Target:", target,
            "Omit occluded or uncertain views. Never substitute a different object.",
            "Return JSON only, keyed by camera name, each value a box. Return {} if unseen.",
            "Prefer", preferred, "when visible.", self.rules.get("ground", ""), _BOX,
        ))
        try:
            reply = self._ask([images[name] for name in names], prompt, operation="relocate")
            if not isinstance(reply, dict):
                raise OnlineVLMError("Expected camera boxes")
            for camera in sorted(names, key=lambda name: name != preferred):
                selection = self._plan_selection(images[camera], reply.get(camera))
                if selection:
                    yield camera, selection
        except (OnlineVLMError, ValueError) as exc:
            _logger.warning("Multi-view grounding failed: %s", exc)

    def _review_placement(self, image, context, views):
        """Locate the released instance in the current global frame, never the old pick frame."""
        loop = self.loop
        obj, destination = context["pending"][0]
        container = loop.placement_boxes[destination_name(destination)]
        images = [image]
        prompt = (
            f"Locate the {obj} in this image. It may be inside a container or on the table. "
            "Give its tight box, not the container. Use free unless visibly held, on the rim or unclear. "
            'Return JSON only: {"object":[x1,y1,x2,y2],"state":"free",'
            '"remaining":[["name","destination",[x1,y1,x2,y2]]]}. '
            "States: free, held, rim, uncertain. Normalize boxes to 0-1000. "
            "List only other unsorted items in remaining. Include new items. "
            f"Goal: {context['goal']} Other planned pairs: {json.dumps(context['pending'][1:])}."
        )
        prompt += " " + self.rules.get("review", "")
        if loop.multiview and views:
            images.extend(views[k] for k in ALL_CAMERAS if k != GLOBAL_CAMERA and k in views)
            prompt += " Box in the first global image. Use wrist images only to check what is held."
        if "earlier" in context:
            prompt += " Include misplaced earlier items: " + json.dumps(context["earlier"])
        reply = self._ask(images, prompt, operation="review", tokens=self.plan_tokens)
        if not isinstance(reply, dict):
            raise OnlineVLMError("Expected a placement review")
        status = reply.get("state")
        if status == "held":
            if (loop.evidence or {}).get("jaw_reopened"):
                return SceneReview("uncertain", [])
            target = self._plan_selection(image, list(container))
            return SceneReview("retry_place", [], target)
        box = reply.get("object")
        pick = self._plan_selection(image, box)
        if not pick or status not in ("free", "rim"):
            return SceneReview("uncertain", [])
        if status == "rim" or not is_bbox_center_inside(container, box):
            return SceneReview("retry_pick", [], pick)
        if (loop.evidence or {}).get("jaw_reopened") is False or bbox_iou(container, box) > .6:
            return SceneReview("uncertain", [])

        items = reply.get("remaining")
        if not isinstance(items, list):
            raise OnlineVLMError("Expected remaining items")
        remaining = []
        for row in items:
            if not isinstance(row, list) or len(row) not in (2, 3):
                raise OnlineVLMError("Expected [object, destination, box]")
            pair = _pair(row[:2])
            box = row[2] if len(row) == 3 else None
            selection = self._plan_selection(image, box)
            assigned = loop.placement_boxes.get(destination_name(pair[1]))
            if selection and assigned and is_bbox_center_inside(assigned, box):
                continue
            if not selection and pair not in context["pending"][1:]:
                raise OnlineVLMError("Unlocated item outside the remaining plan")
            remaining.append((pair, selection))
        return SceneReview("placed", [pair for pair, _ in remaining], remaining[0][1] if remaining else None)

    def review(self, image, state, placing, *, views=None) -> SceneReview:
        try:
            return self._review(image, state, placing, views)
        except (OnlineVLMError, ValueError) as exc:
            _logger.warning("Scene review deferred: %s", exc)
            return SceneReview("uncertain", [])

    def _review(self, image, state, placing, views):
        """Verify the effect and locate the next target in the same slow call."""
        loop = self.loop
        idx = state.progress_idx
        can_remove = loop.reason == "timeout" and not placing and not self.single_action
        context = dict(
            goal=state.task_context.instruction, reason=loop.reason,
            action=self.single_action or ("place" if placing else "pick"),
            pending=list(zip(state.target_labels[idx:], state.target_placements[idx:])),
        )
        obj, destination = context["pending"][0]
        question = f"Image 1 is before, image 2 is now. Check {obj} at {destination}. "
        if loop.trigger == "final" and idx:
            context["earlier"] = list(zip(state.target_labels[:idx], state.target_placements[:idx]))
            question += ("Check the whole goal too. Earlier transfers may be unverified. "
                         "Include visible unfinished work from earlier transfers in remaining. ")
        if (placing and self.spec.subtasks.placement_by_category and self.spec.exclude_movables_inside_placements
                and loop.active_placement == (idx, destination)):
            return self._review_placement(image, context, views)
        if self.single_action:
            question += "Use completed only for visible success. Otherwise use retry and box the same object."
            retries = ("retry",)
            success = "completed"
        else:
            if placing:
                question += ("Use placed if the object moved to the correct destination and was released. "
                             "Look for it at the destination and check its original location. ")
            question += ("Use retry_pick and box the object if unchanged, dropped or misplaced. "
                         "Use retry_place and box the destination only if the gripper visibly holds the object.")
            retries = ("retry_pick", "retry_place")
            success = "placed" if placing else None
        if loop.evidence:
            context["monitor"] = loop.evidence
            question += " Verify the monitor hint independently against the images."
        if can_remove:
            question += " Use removed only if the target clearly left the scene and the gripper is empty."
        prompt = " ".join((
            question, "If occluded or ambiguous use uncertain. Return JSON only:",
            '{"outcome":"...","remaining":[["object","destination"]],"box":[x1,y1,x2,y2]}.',
            "For retries keep the pair. Otherwise list all unfinished transfers including new items "
            "and box the first object. "
            "If none, remaining=[] and box=null. Box in the latest image.",
            self.rules.get("plan", ""), self.rules.get("review", ""), self.rules.get("ground", ""), _BOX,
            "Input:", json.dumps(context, ensure_ascii=False),
        ))
        images = [loop.before, image]
        current = {GLOBAL_CAMERA: image}
        if loop.multiview and views:
            current = {name: views[name] for name in ALL_CAMERAS if name in views}
            images = [loop.before, *current.values()]
            prompt += (
                " Image order: global before, then current views " + json.dumps(list(current)) +
                ". Check both wrists for what is actually held. A different object is not success."
                " Use global for scene positions. Add camera (current view name) to JSON"
                " and give the box in that view. Use a wrist if global is obscured."
            )
        reply = self._ask(images, prompt, operation="review", tokens=self.plan_tokens)
        if not isinstance(reply, dict):
            raise OnlineVLMError("Expected a scene review object")
        outcome = reply.get("outcome")
        if outcome == "uncertain":
            return SceneReview("uncertain", [])
        remaining = []
        if (success and outcome == success) or (can_remove and outcome == "removed"):
            if not isinstance(reply.get("remaining"), list) or "box" not in reply:
                raise OnlineVLMError("Incomplete scene review")
            remaining = [_pair(item) for item in reply["remaining"]]
            if outcome == "removed" and context["pending"][0] in remaining:
                raise OnlineVLMError("Removed target still pending")
            if not remaining:
                if reply["box"] is not None:
                    raise OnlineVLMError("Unexpected box for an empty plan")
                return SceneReview(outcome, [])
        elif outcome not in retries:
            raise OnlineVLMError("Invalid review outcome")
        camera = reply.get("camera", GLOBAL_CAMERA)
        if not isinstance(camera, str) or camera not in current:
            raise OnlineVLMError("Unknown review camera")
        selection = self._plan_selection(current[camera], reply.get("box"))
        if not selection and not (loop.multiview and outcome in retries):
            raise OnlineVLMError("Missing current target box")
        return SceneReview(outcome, remaining, selection, camera)

    def _plan_selection(self, image, box):
        try:
            return select_normalized_box(box, image.size, max_area=self.max_area, source="joint_plan")
        except ValueError:
            return None

    def _seed(self, image, box):
        selection = self._plan_selection(image, box)
        if selection:
            return {"box": box, "patch": _patch(image, selection.bbox_xyxy).tobytes().hex()}

    def destination_selection(self, image, task_state, index):
        """Use the render snapshot's index even if the monitor has already advanced."""
        seeds = task_state.metadata.get("global_seeds", ())
        seed = seeds[index].get("destination") if index < len(seeds) else None
        return self._plan_selection(image, seed["box"]) if seed else None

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
        if role == "destination" and self.inherit_plan:
            # Container contents change after every release, even with a fixed rim.
            return selection if seed_transport_from_reset(self.config) else None
        before = Image.frombytes("RGB", (8, 8), bytes.fromhex(seed["patch"]))
        current = _patch(image, selection.bbox_xyxy)
        if max(ImageStat.Stat(ImageChops.difference(before, current)).mean) <= 24:
            return selection

    def prepare(self, task_state, decision, event: Event) -> str:
        stage = decision.confirmed_stage
        role = "destination" if action_pattern_group(stage) == "contact" else "object_to_pick"
        key = (task_state.progress_idx, role)
        recovering = event in (Event.EXECUTION_FAILED, Event.GROUNDING_LOST)
        if recovering and not (self.fixed_destinations and role == "destination"):
            if not self.inherit_plan:
                task_state.metadata.pop("global_seeds", None)
            elif seeds := task_state.metadata.get("global_seeds"):
                seeds[key[0]].pop(role, None)
        # /monitor can run several times before /reason gets a usable frame.
        # Keep a confirmed transition pending until its first routed acquisition.
        if key != self.key or recovering:
            self.key = key
            self.request = ReasoningRequest.GROUND if self.inherit_plan else event.reasoning_request
            self.localized = False
            self.failed = event == Event.EXECUTION_FAILED
        return current_visual_target(task_state, stage)

    def _plan_and_ground(self, image, state, context):
        idx = state.progress_idx
        if not self.loop:
            context["completed_objects"] = state.target_labels[:idx]
        context["pair"] = [state.target_labels[idx], state.target_placements[idx]]
        prompt = " ".join((_NEXT, self.rules.get("plan", ""), self.rules.get("ground", ""), _BOX))
        prompt += "\nInput: " + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        result = self._ask([image], prompt, operation="plan_and_ground")
        if not isinstance(result, list) or len(result) != 2:
            raise OnlineVLMError("Expected one box and one subtask pair")
        box, pair = result
        label, destination = _pair(pair)
        if self.loop and [label, destination] != context["pair"]:
            raise OnlineVLMError("Cannot change the held object's transfer")
        if context["target_role"] == "object_to_pick":
            state.target_labels[idx] = label
        state.target_placements[idx] = destination
        return self._plan_selection(image, box)

    def ground(self, *, camera, image, decision, task_state, prompt) -> GroundingSelection:
        idx, role = self.key
        if self.fixed_destinations and role == "destination":
            selection = self.destination_selection(image, task_state, idx) if camera == GLOBAL_CAMERA else None
            return selection or GroundingSelection(None, "joint_missing")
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
                check_pick = camera == GLOBAL_CAMERA and role == "object_to_pick"
                seeds = task_state.metadata.get("global_seeds")
                pick = seeds[idx].get(role) if check_pick and seeds else None
                selection = self._take_seed(image, task_state) if camera == GLOBAL_CAMERA else None
                if not selection:
                    # A miss gets the full context on a fresh frame, never a second round trip here.
                    localized, self.localized = self.localized, False
                    selection = ground_target(image, context, ask=self._ask,
                                              max_area=self.max_area if camera == GLOBAL_CAMERA else self.wrist_max_area,
                                              localized=localized,
                                              rules=self.rules.get("ground", ""))
                    if check_pick and selection:
                        for box in task_state.metadata.get("container_boxes", ()):
                            container = self._plan_selection(image, box)
                            if container and bbox_iou(selection.bbox_xyxy, container.bbox_xyxy) > .6:
                                # A bag lining a bin is not the loose bag on the table.
                                _logger.warning("Rejected container as pick %s", prompt)
                                selection = _visible_pick(image, pick)
                                break
            if selection:
                self.localized = True
                self.failed = False
                return selection
        except (ValueError, OnlineVLMError) as exc:
            _logger.warning("Online grounding failed for %s: %s", camera, exc)
        return GroundingSelection(None, "joint_missing")
