"""Piper sensor adapter. All joint indexing and grasp/release state live here."""
from __future__ import annotations

import math

import numpy as np

from hint.core.routing import ALL_CAMERAS, GLOBAL_CAMERA
from .actions import ActionProfile, Completion
from .contact import PlacementContact, explicit_effort, torque_prompt
from .history import ProprioWindow
from .stability import PendingSwitch, Stability
from .types import MonitorInput, RobotEvidence


class Piper:
    def __init__(self, cfg, stability: Stability):
        self.cfg = cfg
        self.stability = stability
        self.fps = cfg["window_fps"]
        self.threshold = cfg["open_width"]
        self.closed = cfg["closed_width"]
        self.min_grasp = cfg["min_grasp_width"]
        self.thin_effort = cfg.get("thin_grasp_min_effort")
        if not 0 <= self.min_grasp < self.threshold or not 0 < self.fps < math.inf:
            raise ValueError("Invalid Piper gripper width or window_fps")
        if self.thin_effort is not None and self.thin_effort <= 0:
            raise ValueError("thin_grasp_min_effort must be positive")
        self.reset()

    def reset(self):
        self.grasping = False
        self.width = None
        self.reached = [False, False]
        self.ready_to_open = np.zeros(2, dtype=bool)
        self.releasing_arm = None
        self.released = False
        self._clear_opening()
        self.interrupt()

    def begin(self, previous, current):
        """An immediate release can span the boundary between two actions."""
        arm, width = self.arm, self.width
        self.reset()
        self.grasping = current == Completion.GRASP
        if previous == Completion.GRASP:
            self.arm, self.initial_width = arm, width
        # After withdrawal the same hand may already be open for its next reach.
        if previous == Completion.RETREAT and arm is not None:
            self.ready_to_open[arm] = True
        if previous == Completion.RELEASE and current == Completion.GRASP:
            self.releasing_arm = arm

    def interrupt(self):
        if self.grasping and not self.open_confirmed:
            self._clear_opening()
        self.grip_pose = None
        self.pending_empty.clear()
        self.pending_release = PendingSwitch()
        self.previous_window = None
        self.placement = PlacementContact()

    def _clear_opening(self):
        self.pending_open = PendingSwitch()
        self.pending_empty = PendingSwitch()
        self.open_confirmed = False
        self.arm = None
        self.max_width = 0.
        self.grip_pose = None

    def _arm(self, widths, dense):
        if not self.grasping:
            if self.arm is None:
                self.arm = int(np.argmax(widths))
                self.initial_width = widths[self.arm]
            return self.arm

        # Ignore an already open parked hand and the tail of a previous release.
        self.ready_to_open |= widths < self.threshold
        if dense is not None:
            self.ready_to_open |= widths - dense[:, [6, 13]].min(axis=0) > .005
        arm = self.releasing_arm
        if arm is not None:
            if widths[arm] < self.closed or (dense is not None and dense[:, 7 * arm + 6].min() < self.closed):
                self.releasing_arm = None
            else:
                self.ready_to_open[arm] = False
        if self.arm is not None and not self.open_confirmed and widths[self.arm] < self.threshold:
            self._clear_opening()
        if self.arm is None:
            eligible = np.where(self.ready_to_open, widths, -np.inf)
            if eligible.max() >= self.threshold:
                self.arm = int(np.argmax(eligible))
        return self.arm if self.arm is not None else int(np.argmax(widths))

    def _empty_grasp(self, now, effort):
        thin = (self.thin_effort is not None and self.width > 0 and effort is not None
                and effort[7 * self.arm + 6] <= -self.thin_effort)
        empty = self.width <= self.min_grasp and not thin
        # Thin items may stay at a tiny gap even when torque samples disappear.
        if not self.grasping:
            empty = empty and self.width < self.initial_width
        return self.stability.confirm(self.pending_empty, self.arm if empty else None, now)

    def _grasp(self, now, pose, velocity, effort, current, loaded):
        arm = self.arm
        j = 7 * arm
        jaw = j + 6
        width = self.width
        self.open_confirmed |= self.stability.confirm(self.pending_open, arm, now)
        if self.previous_window is not None and current is not None:
            stable = min(self.previous_window.states[-1, jaw], current.states[-1, jaw], width)
            self.max_width = max(self.max_width, stable)
        if self._empty_grasp(now, effort):
            failed = self.open_confirmed
            self._clear_opening()
            return False, False, failed

        contracted = self.max_width - width > .003
        steady = velocity is not None and abs(velocity[jaw]) < self.cfg["jaw_speed"]
        if not self.open_confirmed or not contracted or not steady:
            self.grip_pose = pose if contracted else None
            return False, False, False
        if self.grip_pose is None:
            self.grip_pose = pose
        moved = np.linalg.norm(pose - self.grip_pose) > self.cfg["reach_angle"]
        if width <= self.min_grasp:
            held = not self.pending_empty.count and moved
            return held, held, False
        return True, loaded or moved or (effort is None and self.reached[arm]), False

    def _release(self, now, shoulder, dense, rule):
        limit = self.initial_width + self.cfg["release_delta"][rule.value]
        if not self.pending_release.count:
            self.release_angle = shoulder
        opened = self.width > limit
        self.max_width = max(self.max_width, self.width) if opened else self.width
        if self.stability.confirm(self.pending_release, "opening" if opened else None, now):
            return True
        # Recover a sustained release between two sparse policy observations.
        n = max(self.stability.frames, 1 + math.ceil(self.stability.seconds * self.fps))
        if dense is None or len(dense) < n:
            return False
        j = self.arm * 7
        widths = dense[:, j + 6]
        runs = np.lib.stride_tricks.sliding_window_view(widths, n)
        sustained = np.flatnonzero(np.all(runs > limit, axis=1))
        if not sustained.size:
            return False
        self.release_angle = dense[sustained[0], j + 1]
        self.max_width = max(self.max_width, widths.max())
        return True

    def _place(self, now, shoulder, velocity, dense, rule):
        self.released = self.released or self._release(now, shoulder, dense, rule)
        if not self.released:
            return False, False
        if rule == Completion.RETREAT:
            distance = abs(self.release_angle - shoulder)
            j = self.arm * 7
            still = velocity is not None and np.max(np.abs(velocity[j:j+3])) < .1
            clear = abs(shoulder) < .7 or (abs(shoulder) < 1.1 and still)
            # A hand can stay open for the next pick. Require clearance over
            # the sensor window so the first opening over the board cannot count.
            threshold = self.cfg["retreat_angle"]
            open_clear = (self.width >= self.threshold and velocity is not None
                          and abs(velocity[j+6]) < self.cfg["jaw_speed"]
                          and np.all(np.abs(dense[:, j+1] - self.release_angle) > threshold))
            return distance > threshold, open_clear or (clear and self.width < self.closed)
        if rule == Completion.ALIGN:
            self.max_width = max(self.max_width, self.width)
            return True, self.max_width - self.width > self.closed and self.width < self.threshold
        return True, rule == Completion.RELEASE or self.width < self.closed

    def observe(self, sample: MonitorInput, profile: ActionProfile, now, elapsed, style) -> RobotEvidence:
        rule = profile.completion
        if rule == Completion.VISUAL:
            return RobotEvidence()
        # low_dim is joint space even when robot_state contains TCP coordinates.
        joints = np.asarray(sample.low_dim, dtype=float).reshape(-1) if sample.low_dim is not None else None
        raw = joints if joints is not None and joints.size in (14, 28) else sample.robot_state
        vec = np.asarray(raw, dtype=float).reshape(-1)[:14]
        if vec.size != 14 or not np.isfinite(vec).all():
            self.interrupt()
            return RobotEvidence()
        force = self.cfg["use_force"]
        explicit = explicit_effort(sample.low_dim) if force else None
        current = ProprioWindow.from_request(sample.low_dim_window, elapsed=elapsed, fps=self.fps,
                                             use_force=force, explicit_effort=explicit)
        dense = current.states if current is not None else None
        velocity = current.velocity() if current is not None else None
        effort = current.effort if current is not None else explicit
        if dense is not None:
            for arm in (0, 1):
                joints = slice(arm * 7, arm * 7 + 3)
                self.reached[arm] |= bool(np.linalg.norm(np.ptp(dense[:, joints], axis=0)) > self.cfg["reach_angle"])
        widths = vec[[6, 13]]
        arm = self._arm(widths, dense)
        side = ("left", "right")[arm]
        shoulder, self.width = vec[7 * arm + 1], widths[arm]
        hand = GLOBAL_CAMERA
        compatible = supported = failed = False
        near = adjusting = False
        if not self.grasping:
            compatible, supported = self._place(now, shoulder, velocity, dense, rule)
            # Closing empty before release loses the grasp. Closing after release is normal.
            failed = not self.released and self._empty_grasp(now, effort)
            hint = f"The {side} fingers have opened during placement." if self.released else profile.carrying.format(side=side)
        elif self.arm is not None:
            pose = vec[7 * arm:7 * arm + 3].copy()
            loaded = effort is not None and effort[arm * 7 + 6] < -self.cfg["grasp_min_effort"]
            compatible, supported, failed = self._grasp(now, pose, velocity, effort, current, loaded)
            hand = ALL_CAMERAS[arm + 1] if self.arm is not None else GLOBAL_CAMERA
            hint = f"The {side} fingers " + ("have narrowed and settled." if compatible else "are open for grasping.")
            if compatible and loaded:
                hint += " The jaw is under load."
        else:
            hint = ("No new gripper opening detected." if max(widths) >= self.threshold
                    else "Both grippers are closed, still reaching.")
        if rule == Completion.ALIGN:
            near = self.placement.near_target(now, vec, arm, current, self.previous_window, effort)
            adjusting = (self.placement.slow_since is not None and velocity is not None
                         and abs(velocity[arm * 7]) > .01)
            if near:
                hint += " " + profile.alignment
        if style in {"state", "history"}:
            hint += self._describe(vec, widths, side, velocity, arm)
        hint += torque_prompt(effort)
        if style == "history" and current is not None:
            hint += current.describe()
        self.previous_window = current
        return RobotEvidence(
            hand=hand, hint=hint, compatible=compatible, supported=supported, failed=failed, moving=any(self.reached),
            opened=self.open_confirmed, released=self.released, motion_available=velocity is not None,
            carrying_wrist=ALL_CAMERAS[arm + 1] if rule == Completion.ALIGN else None,
            near_target=near, adjusting=adjusting,
        )

    def _describe(self, vec, widths, side, velocity, arm):
        def joints(start):
            return ",".join(f"{v:.0f}" for v in np.degrees(vec[start:start+6]))

        motion = "motion unknown"
        if velocity is not None:
            speed = velocity[7 * arm + 6]
            limit = self.cfg["jaw_speed"]
            motion = "opening" if speed > limit else "closing" if speed < -limit else "steady"
        return (f" Joint angles (deg) L[{joints(0)}] R[{joints(7)}]."
                f" Jaw gap (mm) L={widths[0]*1000:.0f} R={widths[1]*1000:.0f}, {side} {motion}.")
