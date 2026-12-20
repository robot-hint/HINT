"""Consecutive evidence and minimum dwell time for online decisions."""
from dataclasses import dataclass


@dataclass
class PendingSwitch:
    value: str | int | None = None
    count: int = 0
    since: float = 0.

    def clear(self) -> None:
        self.value = None
        self.count = 0
        self.since = 0.

    def observe(self, value: str | int, now: float) -> None:
        if value != self.value:
            self.value = value
            self.count = 0
            self.since = now
        self.count += 1

    def ready(self, now: float, frames: int, seconds: float) -> bool:
        return self.count >= frames and now - self.since >= seconds


@dataclass(frozen=True)
class Stability:
    frames: int
    seconds: float

    def confirm(self, pending: PendingSwitch, value, now: float) -> bool:
        if value is None:
            pending.clear()
            return False
        pending.observe(value, now)
        return pending.ready(now, self.frames, self.seconds)
