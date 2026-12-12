"""Zero-shot camera choice and continuous progress for a pick or a place."""
from __future__ import annotations

from collections import deque
import inspect
import logging
import re
import time

import numpy as np
from PIL import Image

from hint.agents.fast.monitor.contact import PlacementContact, read_effort, torque_prompt
from hint.agents.fast.monitor.history import StateHistory, describe_window
from hint.agents.fast.monitor.stability import PendingSwitch
from hint.agents.fast.monitor.types import MonitorInput, MonitorPrediction, StagePredictor, StagePrediction
from hint.agents.fast.router.runtime.registry import StageRegistry
from hint.core.contracts import Event
from hint.core.routing import ALL_CAMERAS, GLOBAL_CAMERA
from hint.tools.vlm.backend import get_vlm_backend


def _resize(image, side, factor):
    scale = min(1., side / max(image.size))
    size = tuple(max(1, round(d * scale / factor)) * factor for d in image.size)
    return image.convert("RGB").resize(size, Image.Resampling.BILINEAR)


class VLMMonitor:
    """One history per active instruction. Camera handoffs keep that history."""

    def __init__(self, config, *, model=None):
        self.cfg = config["agents"]["fast"]
        self.use_force = self.cfg.get("use_force", False)
        self.contact_tracking = self.cfg.get("contact_tracking", False)
        self.wait_for_retreat = self.cfg.get("wait_for_retreat", False)
        if not all(isinstance(flag, bool) for flag in (self.use_force, self.contact_tracking, self.wait_for_retreat)):
            raise ValueError("use_force, contact_tracking and wait_for_retreat must be booleans")
        if self.wait_for_retreat and self.contact_tracking:
            raise ValueError("Select one placement rule: contact_tracking or wait_for_retreat")
        self.min_grasp = float(self.cfg.get("min_grasp_width", .008))
        if not 0 <= self.min_grasp < self.cfg.get("open_width", .04):
            raise ValueError("min_grasp_width must be nonnegative and below open_width")
        self.style = self.cfg.get("prompt", "history")
        if any(self.cfg.get(key, 1) <= 0 for key in ("pick_seconds", "place_seconds", "global_side", "wrist_side")):
            raise ValueError("Monitor image sizes and durations must be positive")
        if self.style not in {"gripper", "visual", "visibility", "state", "history"}:
            raise ValueError(f"Unknown monitor prompt {self.style!r}")
        self.frames = max(1, int(self.cfg.get("stability_frames", 2)))
        self.dwell = max(0., float(self.cfg.get("stability_sec", .075)))
        self.max_gap = float(self.cfg.get("max_gap_sec", .5))
        if self.max_gap <= 0:
            raise ValueError("max_gap_sec must be positive")
        self.window_fps = float(self.cfg.get("window_fps", 30))
        if self.window_fps <= 0:
            raise ValueError("window_fps must be positive")
        self.history = StateHistory(self.cfg.get("history_seconds", .8), self.cfg.get("history_samples", 8))
        self.pending_open = PendingSwitch()
        self.pending_release = PendingSwitch()
        self.pending_camera = PendingSwitch()
        self.pending_done = PendingSwitch()
        self.recent_scores = deque(maxlen=3)
        self.model = model or get_vlm_backend(config, role="fast")
        processor = getattr(getattr(self.model, "processor", None), "image_processor", None)
        self.factor = getattr(processor, "patch_size", 16) * getattr(processor, "merge_size", 2)
        self.reset()

    def reset(self):
        self.key = None
        self.still_since = self.last_pose = None
        self.idle_seconds = 0.
        self.camera = GLOBAL_CAMERA
        self.progress = 0.
        self.history.clear()
        self._clear_opening()
        self.pending_camera.clear()
        self.pending_done.clear()
        self.recent_scores.clear()
        self.occlusion_wrist = None
        self.last_width = None
        self.placement = PlacementContact()
        self.released = self.release_confirmed = False
        self.pending_release.clear()
        self.release_angle = self.release_time = None
        self.max_retreat = 0.
        self.last_latency_s = None

    def _questions(self, instruction, names, placing, hint):
        order = ", ".join(f"{ALL_CAMERAS.index(n)}={n}" for n in names)
        context = f"Task: {instruction}. Camera order: {order}. "
        if self.style in {"gripper", "state", "history"}:
            context += hint
        rule = (
            "Use global while approaching or carrying. When the open gripper blocks the "
            "object in global, switch to its wrist for close-up tracking."
            if self.style != "visibility" else
            "Prefer global unless the arm hides the target AND the target is centered "
            "between widely separated black gripper fingers in a wrist view."
        )
        if placing and self.contact_tracking:
            rule = ("Prefer global during transport. Use the carrying wrist for fine alignment "
                    "when the block reaches the slot or the peg approaches the hole.")
        camera = context + " Which camera should track the target? " + rule + (
            "\n0 = global\n1 = left wrist\n2 = right wrist\nAnswer with the camera number only."
        )
        anchors = (
            "0=just grasped, 3=lifting, 5=carrying, 7=over basket, 9=released into basket."
            if placing else
            "0=arm far away, 3=approaching object, 5=above it, 7=open fingers around it, "
            "9=securely grasped and lifted."
        )
        if placing and self.contact_tracking:
            anchors = ("0=just grasped, 3=lifting, 5=carrying, 7=aligning at the slot or hole, "
                       "9=seated and released.")
        elif placing and self.wait_for_retreat:
            anchors = ("0=just grasped, 3=carrying, 5=over the board, 7=letter released, "
                       "9=arm withdrawn from the board.")
        progress = context + " How far along is this entire action? " + anchors + " Reply with one digit."
        return [(camera, "".join(str(ALL_CAMERAS.index(n)) for n in names)), (progress, "0123456789")]

    def _clear_opening(self):
        self.pending_open.clear()
        self.open_confirmed = False
        self.arm = self.last_shoulder = None
        self.max_width = 0.
        self.peak_shoulder = -np.inf

    def _placement_release(self, width, shoulder, threshold, now, side):
        if self.contact_tracking:
            # Slender pegs may already be below 10 mm while still held.
            # Require an actual reopening followed by a separate re-close.
            self.max_width = max(self.max_width, width)
            if not self.release_confirmed:
                self.released = width > self.initial_width + .008
                if self.released:
                    self.pending_release.observe("opening", now)
                    self.release_confirmed = self.pending_release.ready(now, self.frames, self.dwell)
                else:
                    self.pending_release.clear()
                    self.max_width = width
            done = self.release_confirmed and self.max_width - width > .01 and width < threshold
        elif self.wait_for_retreat:
            if not self.released and width > self.initial_width + .008:
                self.released = True
                self.release_angle, self.release_time = shoulder, now
            # Consecutive letters can be picked with the same hand still open.
            done = False
            if self.released:
                retreat = self.release_angle - shoulder
                since = now - self.release_time
                self.max_retreat = max(self.max_retreat, retreat)
                closed = width < .01 and (retreat > 1.4 or since >= 3.5)
                open_next = width >= threshold and self.max_retreat - retreat > .025
                done = self.max_retreat > .4 and (closed or open_next)
        else:
            self.released |= width > self.initial_width + .002
            done = self.released and width < .01
        hint = "Object released." if self.released else "Carrying the object to a basket."
        if self.wait_for_retreat and not self.released:
            hint = f"Carrying a letter to the board with the {side} gripper."
        if self.contact_tracking and not self.released:
            hint = f"Carrying the part with the {side} gripper."
        return done, hint

    def _gripper(self, state, placing, now, effort):
        """Piper has two 6-DOF arms, each followed by its jaw width in metres."""
        if not self.cfg.get("use_gripper", True):
            return None, "", False
        vec = np.asarray(state, dtype=float).reshape(-1)[:14]
        if vec.size != 14 or not np.isfinite(vec).all():
            return None, "", False
        # A prolonged pause must not look like progress. Ignore joint jitter.
        if self.last_pose is None or np.max(np.abs(vec - self.last_pose)) > .005:
            self.last_pose = vec.copy()
            self.still_since = now
        self.history.append(now, vec)
        widths = vec[[6, 13]]
        threshold = self.cfg.get("open_width", .04)
        if not placing and not self.open_confirmed and self.arm is not None and widths[self.arm] < threshold:
            self._clear_opening()
        if self.arm is None and (placing or max(widths) >= threshold):
            self.arm = int(np.argmax(widths))
            self.initial_width = widths[self.arm]
            self.opened_at = now
        arm = self.arm if self.arm is not None else int(np.argmax(widths))
        width = widths[arm]
        side = ("left", "right")[arm]
        shoulder = vec[7 * arm + 1]
        delta = 0. if self.last_width is None else width - self.last_width
        self.last_width = width
        motion = "opening" if delta > .002 else "closing" if delta < -.002 else "steady"
        if placing:
            hand = GLOBAL_CAMERA
            done, hint = self._placement_release(width, shoulder, threshold, now, side)
        elif self.arm is not None:
            # Count opening and wrist votes concurrently. An isolated spike must
            # not latch this arm through later readings below the open threshold.
            if not self.open_confirmed:
                self.pending_open.observe(arm, now)
                self.open_confirmed = self.pending_open.ready(now, self.frames, self.dwell)
            self.max_width = max(self.max_width, width)
            self.peak_shoulder = max(self.peak_shoulder, shoulder)
            # A failed empty close must not advance to placement. The shoulder
            # reverses direction as the gripper lifts from the tabletop.
            lifted = self.peak_shoulder - shoulder > .015
            # The elbow may lift first while the shoulder stays still.
            settled = (now - self.opened_at > .8 and abs(delta) < .002
                       and self.last_shoulder is not None and abs(shoulder - self.last_shoulder) < .01)
            self.last_shoulder = shoulder
            loaded = (effort is not None and effort[7 * arm + 6] < -.65
                      and abs(delta) < .002 and self.max_width - width > .008)
            done = (self.open_confirmed and self.max_width - width > .001 and width > self.min_grasp
                    and (loaded or lifted or (settled and self.max_width - width > .018)))
            hand = ALL_CAMERAS[arm + 1]
            hint = f"The {side} gripper is " + ("lifting the object." if done else "open for grasping.")
            if width <= self.min_grasp:
                self._clear_opening()
                hand = GLOBAL_CAMERA
        else:
            hand, hint, done = GLOBAL_CAMERA, "Both grippers are closed, still reaching.", False
        if self.style in {"state", "history"}:
            def joints(start):
                return ",".join(f"{v:.0f}" for v in np.degrees(vec[start:start+6]))

            hint += (f" Joint angles (deg) L[{joints(0)}] R[{joints(7)}]."
                     f" Jaw gap (mm) L={widths[0]*1000:.0f} R={widths[1]*1000:.0f}, {side} {motion}.")
        return hand, hint, done

    def _route(self, scores, hand, lost, wrist_lost, placing, now, near_target=False):
        best = max(scores, key=scores.get)
        if wrist_lost or self.occlusion_wrist not in scores:
            self.occlusion_wrist = None
        if placing and GLOBAL_CAMERA in scores:
            best = GLOBAL_CAMERA
            if self.contact_tracking and self.arm is not None:
                wrist = ALL_CAMERAS[self.arm + 1]
                # Keep the alignment view until the part is released. Losing the
                # image falls back to global. A lost track can be re-grounded.
                aligned = self.placement.slow_since is not None and scores.get(wrist, 0.) >= .75
                if wrist in scores and (near_target or aligned or self.camera == wrist or lost):
                    best = wrist
        elif hand is not None and hand != GLOBAL_CAMERA:
            self.occlusion_wrist = None
            if hand in scores:
                best = hand
            elif GLOBAL_CAMERA in scores:
                best = GLOBAL_CAMERA
        elif lost:
            wrists = [name for name in scores if name != GLOBAL_CAMERA]
            if wrists:
                best = max(wrists, key=scores.get)
        elif self.occlusion_wrist in scores:
            best = self.occlusion_wrist
        elif hand == GLOBAL_CAMERA and GLOBAL_CAMERA in scores and scores[best] < .95:
            best = GLOBAL_CAMERA

        if self.camera not in scores:  # A missing image cannot be tracked.
            self.camera = best
            self.pending_camera.clear()
        elif best == self.camera:
            self.pending_camera.clear()
        else:
            self.pending_camera.observe(best, now)
            if self.pending_camera.ready(now, self.frames, self.dwell):
                self.camera = best
                self.pending_camera.clear()
                # The tracker drops its frozen flag upon a confirmed handoff.
                if lost and hand in (None, GLOBAL_CAMERA):
                    self.occlusion_wrist = best
        return self.camera

    def _completion(self, evidence, now):
        if not evidence:
            self.pending_done.clear()
            return False
        self.pending_done.observe("done", now)
        if not self.pending_done.ready(now, self.frames, self.dwell):
            return False
        # Use only the previous confirmed action progress. Persistent physical
        # evidence can override the gate, but a timer alone can never do so.
        limit = self.cfg.get("override_after_frames", 4)
        return (self.progress >= self.cfg.get("completion_progress", .55)
                or (limit > 0 and self.pending_done.count >= limit))

    def update(self, sample: MonitorInput) -> MonitorPrediction:
        return self.predict(
            sample.images, sample.robot_state, instruction=sample.instruction,
            placing=sample.placing, low_dim_window=sample.low_dim_window, low_dim=sample.low_dim,
            tracking_valid=sample.tracking_valid, global_lost=sample.global_lost,
            wrist_lost=sample.wrist_lost, now=sample.now,
        )

    def predict(self, images, state, *, instruction, placing, low_dim_window=None, low_dim=None,
                global_lost=False, wrist_lost=False, tracking_valid=None, now=None):
        started = time.perf_counter()
        now = started if now is None else now
        names = [n for n in ALL_CAMERAS if images.get(n) is not None]
        if not names:
            raise ValueError("Monitor needs at least one camera")
        key = (instruction, placing)
        if key != self.key:
            self.reset()
            self.key = key
            self.start = self.last_time = self.window_start = now
        if now < self.last_time:
            raise ValueError("Monitor timestamps must be monotonic")
        if now - self.last_time > self.max_gap:
            if not placing and not self.open_confirmed:
                self._clear_opening()
            self.pending_camera.clear()
            self.pending_release.clear()
            self.pending_done.clear()
            self.history.clear()
            self.recent_scores.clear()
            self.last_width = self.last_shoulder = None
            self.idle_seconds += now - self.last_time
            self.last_time = self.window_start = now
            self.placement = PlacementContact()

        effort = None
        if self.use_force:
            effort = read_effort(low_dim_window, low_dim, elapsed=now-self.window_start, fps=self.window_fps)
        hand, hint, contact = self._gripper(state, placing, now, effort)
        hint += torque_prompt(effort)
        seconds = self.cfg.get("place_seconds", 3.) if placing else self.cfg.get("pick_seconds", 7.)
        if self.still_since is not None:
            self.idle_seconds += max(0., now - max(self.still_since + 1., self.last_time))
        self.last_time = now
        elapsed = max(0., now - self.start - self.idle_seconds)
        if self.style == "history":
            if hand is not None:
                hint += describe_window(low_dim_window, elapsed=now-self.window_start, fps=self.window_fps)
            status = "unknown" if tracking_valid is None else ("valid" if tracking_valid else "unconfirmed")
            if global_lost or wrist_lost:
                status = "lost"
            hint += (f" {self.history.describe()} Previous view {self.camera}, track {status}, "
                     f"progress {self.progress:.2f}. Elapsed {now-self.start:.1f}s, "
                     f"active {elapsed:.1f}s, typical duration {seconds:g}s.")

        near_target = False
        if self.contact_tracking and placing and hand is not None:
            near_target = self.placement.near_target(self.history, self.arm, elapsed, effort)
            if near_target:
                hint += " Motion slowed after lowering. Check for alignment at the destination."
        frames = [_resize(images[n], self.cfg.get("global_side", 384) if n == GLOBAL_CAMERA
                          else self.cfg.get("wrist_side", 160), self.factor) for n in names]
        questions = self._questions(instruction, names, placing, hint)
        camera_probs, progress_probs = self.model.score_choices(frames, questions)
        scores = dict(zip(names, camera_probs))
        camera = self._route(scores, hand, global_lost, wrist_lost, placing, now, near_target)
        visual = float(np.dot(progress_probs, np.linspace(0, 1, 10)))
        self.recent_scores.append(visual)
        estimate = .65 * min(elapsed / seconds, .95) + .35 * float(np.median(self.recent_scores))
        if not placing and self.open_confirmed:
            estimate = max(.68, estimate)
        if placing and self.released:
            estimate = max(.65 if self.wait_for_retreat else .8, estimate)
        # Never advance the plan based on elapsed time or a single frame.
        evidence = contact if hand is not None else progress_probs[9] > .6
        complete = self._completion(bool(evidence), now)
        self.progress = 1. if complete else max(self.progress, min(.95, estimate, elapsed / seconds * 1.5))
        self.last_latency_s = time.perf_counter() - started
        wrist = hand if hand != GLOBAL_CAMERA else None
        return MonitorPrediction(
            cameras=(camera,), progress=self.progress, progress_scope="subtask",
            event=Event.SUBTASK_COMPLETED.value if complete else Event.CONTINUE.value,
            open_wrist=wrist, visual_progress=visual, camera_scores=scores,
        )


# Compatibility for callers using a text-generating two-number monitor.
_logger = logging.getLogger(__name__)

# Qwen-VL merges 14px patches by 2, so one visual token covers 28x28 pixels.
_PATCH_FACTOR = 28
_ANSWER = re.compile(
    r"(?<!\d)([012])(?!\d)\s*[,:; ]+\s*(0(?:\.\d+)?|1(?:\.0*)?|\.\d+)"
)


def parse_camera_progress(text: str) -> tuple[int, float]:
    """Parse ``camera progress`` from a short model reply."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
    match = _ANSWER.search(cleaned)
    if match is None:
        raise ValueError(f"expected 'camera progress', got {text!r}")
    progress = min(1.0, max(0.0, float(match.group(2))))
    return int(match.group(1)), progress


def _fit_image(image: Image.Image, side: int) -> Image.Image:
    image = image.convert("RGB")
    if side <= 0:
        return image
    width, height = image.size
    long_side = max(width, height)
    if long_side <= side:
        return image
    scale = side / float(long_side)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.BILINEAR)


class VLMStagePredictor(StagePredictor):
    def __init__(self, config, *, model=None):
        fast = config["agents"]["fast"]
        self.registry = StageRegistry.from_config(config)
        self.model = model or get_vlm_backend(config, role="fast")
        self.max_new_tokens = int(fast.get("max_new_tokens", 16))
        self.image_side = int(fast.get("image_side", 224))
        image_tokens = max(4, int(fast.get("image_tokens", 64)))
        self.min_pixels = 4 * _PATCH_FACTOR * _PATCH_FACTOR
        self.max_pixels = image_tokens * _PATCH_FACTOR * _PATCH_FACTOR
        self.complete_at = float(fast.get("complete_at", 0.9))
        self._passes_pixels = "max_pixels" in inspect.signature(self.model.generate).parameters
        self.reset()

    def reset(self):
        self.previous = None
        self.last_latency_s = None

    def predict(self, images, low_dim_vec, *, low_dim_window=None,
                instruction="", active_target="", stage_id=None):
        del low_dim_vec, low_dim_window
        ordered = [
            (index, name, images[name])
            for index, name in enumerate(ALL_CAMERAS)
            if name in images and images[name] is not None
        ]
        if not ordered:
            raise ValueError("VLM router needs at least one camera image")
        prompt = self._prompt(ordered, instruction, active_target)
        frames = [_fit_image(image, self.image_side) for _, _, image in ordered]
        started = time.perf_counter()
        text = self._generate(frames, prompt)
        self.last_latency_s = time.perf_counter() - started
        camera_index, progress = parse_camera_progress(text)
        selected = {index: name for index, name, _ in ordered}
        if camera_index not in selected:
            raise ValueError(f"Monitor selected unavailable cameras: ({camera_index},)")
        held_stage = self.registry.default_stage_id if stage_id is None else int(stage_id)
        event = (
            Event.SUBTASK_COMPLETED.value
            if progress >= self.complete_at
            else Event.CONTINUE.value
        )
        prediction = StagePrediction(
            stage_id=held_stage,
            confidence=1.0,
            progress=progress,
            cameras=(selected[camera_index],),
            event=event,
        )
        self.previous = prediction.to_payload()
        hz = 1.0 / self.last_latency_s if self.last_latency_s else 0.0
        _logger.info(
            "vlm router camera=%d (%s) progress=%.2f event=%s %.0f ms (%.1f Hz) raw=%r",
            camera_index,
            selected[camera_index],
            progress,
            event,
            self.last_latency_s * 1000,
            hz,
            text,
        )
        return prediction

    def _prompt(self, ordered, instruction: str, active_target: str) -> str:
        listing = ", ".join(f"{index}={name}" for index, name, _ in ordered)
        subtask = (instruction or "").strip() or "the current manipulation subtask"
        target = (active_target or "").strip()
        target_line = f"Target: {target}.\n" if target else ""
        return (
            f"Camera images, in order: {listing}.\n"
            f"Current subtask: {subtask}.\n"
            f"{target_line}"
            "Pick the one camera that best shows the target for tracking and visual highlighting. "
            "Estimate subtask progress from 0 (not started) to 1 (finished).\n"
            "Reply with only the camera id and the progress, separated by a space. No other words."
        )

    def _generate(self, images, prompt: str) -> str:
        kwargs = {"max_new_tokens": self.max_new_tokens}
        if self._passes_pixels:
            kwargs["min_pixels"] = self.min_pixels
            kwargs["max_pixels"] = self.max_pixels
        return self.model.generate(images, prompt, **kwargs)
