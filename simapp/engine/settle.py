"""When the liver has stopped moving: max node speed below a limit for a hold time, after the load ramp."""
from __future__ import annotations


class SettleDetector:
    def __init__(self, speed_limit: float, hold_time: float, not_before: float):
        self.speed_limit, self.hold_time, self.not_before = speed_limit, hold_time, not_before
        self._since: float | None = None

    def update(self, time: float, max_speed: float) -> bool:
        if time < self.not_before or max_speed >= self.speed_limit:
            self._since = None
            return False
        if self._since is None:
            self._since = time
        return time - self._since >= self.hold_time
