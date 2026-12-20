"""Causal Piper torque and placement cues. No frame annotations are required."""
from dataclasses import dataclass

import numpy as np


def explicit_effort(low_dim):
    """Piper effort is joint and jaw torque, not a Cartesian force measurement."""
    if low_dim is not None:
        vector = np.asarray(low_dim, dtype=float).reshape(-1)
        if vector.size == 28 and np.isfinite(vector[14:]).all():
            return vector[14:].copy()
    return None


def torque_prompt(effort):
    if effort is None:
        return ""
    def arm(i):
        return ",".join(f"{x:.2f}" for x in effort[i:i+7])
    return f" Torque Nm (6 joints, jaw) L[{arm(0)}] R[{arm(7)}]."


@dataclass
class PlacementContact:
    """Detect fine alignment after transport in either direction."""

    low: float = np.inf
    high: float = -np.inf
    slow_since: float | None = None
    supported: bool = False

    def near_target(self, now, pose, arm, current, previous, effort):
        j = arm * 7
        self.low = min(self.low, pose[j+1])
        self.high = max(self.high, pose[j+1])
        velocity = current.velocity(.3) if current is not None else None
        if (velocity is None or self.high <= self.low + .1
                or np.linalg.norm(velocity[j:j+3]) > .09):
            self.slow_since = None
            self.supported = False
            return False
        if self.slow_since is None:
            self.slow_since = now
        # Compare filtered loads from two consecutive windows. Do not
        # accumulate torques or infer sample spacing from arrival times.
        before = previous.effort if previous is not None else None
        if effort is None or before is None:
            self.supported = False
        else:
            unloading = abs(before[j+2]) - abs(effort[j+2]) > .45
            self.supported = (self.supported or unloading) and abs(effort[j+6]) > .65
        if self.supported:
            return True
        if now - self.slow_since < .5:
            return False
        # A pause alone cannot establish alignment.
        n = 1 + int((now - self.slow_since) * current.fps)
        span = np.ptp(current.states[-n:, j:j+7], axis=0)
        if span[:6].max() < .001 and span[6] < .001:  # 1 mrad or 1 mm
            self.slow_since = None
            return False
        return True
