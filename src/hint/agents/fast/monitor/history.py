"""Short causal history of observations from the current instruction."""
from collections import deque

import numpy as np


class StateHistory:
    def __init__(self, seconds: float, max_samples: int):
        if seconds <= 0 or max_samples < 2:
            raise ValueError("History requires a positive duration and at least two samples")
        self.seconds = seconds
        self.samples: deque[tuple[float, np.ndarray]] = deque(maxlen=max_samples)

    def clear(self):
        self.samples.clear()

    def append(self, now, state):
        while self.samples and now - self.samples[0][0] > self.seconds:
            self.samples.popleft()
        self.samples.append((now, state.copy()))

    def describe(self):
        if len(self.samples) < 2:
            return ""
        start, first = self.samples[0]
        end, last = self.samples[-1]
        lines = [f"Last {end-start:.2f}s, oldest first:"]
        for side, j in (("L", 0), ("R", 7)):
            gaps = ",".join(f"{vec[j+6]*1000:.0f}" for _, vec in self.samples)
            delta = np.degrees(last[j:j+6] - first[j:j+6])
            angles = ",".join(str(round(v)) for v in delta)
            lines.append(f"{side} jaw mm [{gaps}], joint change deg [{angles}].")
        return " ".join(lines)


def describe_window(window, *, elapsed: float, fps: float) -> str:
    """Summarize dense Piper states within this instruction without casting votes."""
    if window is None or elapsed * fps < 1:
        return ""
    rows = np.asarray(window)
    if rows.ndim != 2 or rows.shape[1] not in (14, 28):
        raise ValueError("low_dim_window must have 14 state or 28 state+effort columns")
    # No per-row timestamps on the wire. Clip to the current uninterrupted span.
    states = np.asarray(rows[-(int(elapsed * fps) + 1):, :14], dtype=float)
    if len(states) < 2 or not np.isfinite(states).all() or not states.any():
        return ""
    details = []
    for side, j in (("L", 0), ("R", 7)):
        gaps = states[:, j+6] * 1000
        travel = np.abs(np.diff(states[:, j:j+6], axis=0)).sum()
        details.append(f"{side} gap {gaps.min():.0f}-{gaps.max():.0f} mm, motion {np.degrees(travel):.0f} deg")
    return f" Last {(len(states)-1)/fps:.2f}s at {fps:g}Hz: " + ", ".join(details) + "."
