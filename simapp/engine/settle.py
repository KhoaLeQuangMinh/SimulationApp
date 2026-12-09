"""When the liver has stopped moving: either windowed surface displacement below a tolerance (default for batch:
last N steps moved < tol, plus midpoint check against oscillation) or max node speed below a limit for a hold time,
after the load ramp."""
from __future__ import annotations

from collections import deque

import numpy as np


class SettleDetector:
    def __init__(self, speed_limit: float, hold_time: float, not_before: float,
                 window_steps: int = 0, tol: float = 0.0005):
        self.speed_limit, self.hold_time, self.not_before = speed_limit, hold_time, not_before
        self.window_steps, self.tol = int(window_steps), float(tol)
        self._since: float | None = None
        self._history: deque[np.ndarray] = deque(maxlen=max(1, self.window_steps + 1))

    def update(self, time: float, max_speed: float, surface: np.ndarray | None = None) -> bool:
        if self.window_steps > 0 and surface is not None:
            self._history.append(np.asarray(surface, float).copy())
            if time < self.not_before or len(self._history) <= self.window_steps:
                return False
            cur = self._history[-1]
            full = float(np.linalg.norm(cur - self._history[0], axis=1).max())
            mid = float(np.linalg.norm(cur - self._history[self.window_steps // 2], axis=1).max())
            return full < self.tol and mid < self.tol
        if time < self.not_before or max_speed >= self.speed_limit:
            self._since = None
            return False
        if self._since is None:
            self._since = time
        return time - self._since >= self.hold_time
