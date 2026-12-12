"""A single request's deployment-sampled Piper window, oldest first."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProprioWindow:
    """An owned snapshot. Never append rows or concatenate overlapping requests."""

    states: np.ndarray
    efforts: np.ndarray | None
    fps: float
    explicit_effort: np.ndarray | None = None

    @property
    def effort(self):
        """Apply the same precedence and filtering on both sides of a comparison."""
        if self.explicit_effort is not None:
            return self.explicit_effort
        if self.efforts is None:
            return None
        recent = self.efforts[-max(1, round(.1 * self.fps)):]
        return np.median(recent, axis=0) if recent.any() else None

    @classmethod
    def from_request(cls, window, *, elapsed, fps, use_force, explicit_effort=None):
        if window is None:
            return None
        rows = np.asarray(window, dtype=float)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        if rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] == 0:
            return None
        # No per-row timestamps on the wire. Exclude samples before this
        # action or interruption. The sender sets the actual window length.
        rows = rows[-(int(elapsed * fps + 1e-9) + 1):]
        state_dim = min(14, int(rows.shape[1]))
        states = np.array(rows[:, :state_dim], dtype=float, copy=True)
        if not np.isfinite(states).all() or not states.any():
            return None
        efforts = None
        extra = rows[:, state_dim:]
        if use_force and extra.shape[1] > 0:
            values = np.asarray(extra, dtype=float)
            if np.isfinite(values).all() and values.any():
                efforts = values.copy()
        return cls(states, efforts, fps, explicit_effort if use_force else None)

    def velocity(self, seconds=.1):
        """Use sensor spacing even if the previous request arrived late."""
        steps = max(1, round(seconds * self.fps))
        if len(self.states) <= steps:
            return None
        return (self.states[-1] - self.states[-1 - steps]) * (self.fps / steps)

    def describe(self):
        if len(self.states) < 2 or self.states.shape[1] < 14:
            return ""
        span = (len(self.states) - 1) / self.fps
        lines = [f" Last {span:.2f}s at {self.fps:g}Hz, oldest first:"]
        for side, j in (("L", 0), ("R", 7)):
            gaps = self.states[:, j+6] * 1000
            joints = self.states[:, j:j+6]
            delta = np.degrees(joints[-1] - joints[0])
            angles = ",".join(str(round(v)) for v in delta)
            # Bound prompt size even for longer deployment windows.
            indices = np.linspace(0, len(gaps)-1, min(len(gaps), 8), dtype=int)
            sequence = ",".join(f"{gap:.0f}" for gap in gaps[indices])
            lines.append(f"{side} gap {gaps.min():.0f}-{gaps.max():.0f} mm, "
                         f"{side} jaw mm [{sequence}], joint change deg [{angles}].")
        return " ".join(lines)
