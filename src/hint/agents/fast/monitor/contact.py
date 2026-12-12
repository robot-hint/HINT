"""Causal Piper torque and placement cues. No frame annotations are required."""
from dataclasses import dataclass

import numpy as np


def read_effort(window, low_dim, *, elapsed, fps):
    """Piper effort is joint and jaw torque, not a Cartesian force measurement."""
    if low_dim is not None:
        vector = np.asarray(low_dim, dtype=float).reshape(-1)
        if vector.size == 28 and np.isfinite(vector[14:]).all():
            return vector[14:]
    if window is None:
        return None
    rows = np.asarray(window)
    if rows.ndim != 2 or rows.shape[1] != 28 or len(rows) == 0:
        return None
    # Median over at most the last 100 ms. No samples before this action or gap.
    count = min(max(1, round(.1 * fps)), int(elapsed * fps) + 1)
    recent = np.asarray(rows[-count:, 14:], dtype=float)
    if not np.isfinite(recent).all() or not recent.any():
        return None
    return np.median(recent, axis=0)


def torque_prompt(effort):
    if effort is None:
        return ""
    def arm(i):
        return ",".join(f"{x:.2f}" for x in effort[i:i+7])
    return f" Torque Nm (6 joints, jaw) L[{arm(0)}] R[{arm(7)}]."


@dataclass
class PlacementContact:
    """Detect fine alignment after carrying and lowering the grasped object."""

    lowest_angle: float = np.inf
    slow_since: float | None = None
    elbow_load: float | None = None

    def near_target(self, history, arm, elapsed, effort):
        now, pose = history.samples[-1]
        j = arm * 7
        self.lowest_angle = min(self.lowest_angle, pose[j+1])
        # Wait for the shoulder to reverse after lifting. Compare the first
        # three joints over real time so changing the request rate is harmless.
        prev = next(((t, p) for t, p in reversed(history.samples) if now - t >= .25), None)
        if prev is None or elapsed < 1.5 or pose[j+1] - self.lowest_angle < .1:
            self.slow_since = self.elbow_load = None
            return False
        t, old = prev
        speed = np.linalg.norm(pose[j:j+3] - old[j:j+3]) / (now - t)
        if speed > .09:
            self.slow_since = self.elbow_load = None
            return False
        if self.slow_since is None:
            self.slow_since = now
        # Contact can unload the elbow while the jaw is still holding the part.
        # Require slow motion as well. Gravity and inertia also change torque.
        support = False
        if effort is not None:
            load = abs(effort[j+2])
            self.elbow_load = max(self.elbow_load or 0., load)
            support = self.elbow_load - load > .45 and abs(effort[j+6]) > .65
        else:
            self.elbow_load = None
        return now - self.slow_since >= .5 or support
