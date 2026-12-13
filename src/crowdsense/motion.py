"""Walking speed of tracked people on the floor, and their motion class (standing, walking, running)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np


class Motion(str, Enum):
    STANDING = "standing"
    WALKING = "walking"
    RUNNING = "running"


@dataclass(frozen=True)
class MotionThresholds:
    """Speeds (m/s) at or above which a person counts as walking and as running."""

    walking: float = 0.3
    running: float = 2.2

    def classify(self, speed: float) -> Motion:
        if speed >= self.running:
            return Motion.RUNNING
        if speed >= self.walking:
            return Motion.WALKING
        return Motion.STANDING

    @classmethod
    def from_settings(cls, raw: dict) -> "MotionThresholds":
        m = raw.get("motion", {})
        return cls(m.get("walking", cls.walking), m.get("running", cls.running))


class SpeedEstimator:
    """Speed of each track from its floor positions.

    The velocity is the least-squares slope of the position over the last ``window_s`` seconds. That is much less
    noisy than the distance between the two end points: far from the camera one pixel is tens of centimetres of floor.
    The speed is then smoothed with an EMA (``ema_alpha``). A track needs ``min_span`` of the window before it gets a
    speed (until then 0, standing). Tracks not seen for ``stale_s`` are forgotten.
    """

    def __init__(self, window_s: float = 1.0, ema_alpha: float = 0.4, stale_s: float = 2.0, min_span: float = 0.7,
                 thresholds: MotionThresholds | None = None):
        self.window_s, self.alpha, self.stale_s, self.min_span = window_s, ema_alpha, stale_s, min_span
        self.thresholds = thresholds or MotionThresholds()
        self._hist: dict[int, deque] = {}
        self._speed: dict[int, float] = {}
        self._vel: dict[int, np.ndarray] = {}

    def update(self, t: float, ids, points) -> dict[int, float]:
        """Add the floor positions (metres) of the tracks ``ids`` at time ``t`` (seconds); returns their speeds."""
        pts = np.asarray(points, float).reshape(-1, 2)
        for i, p in zip(ids, pts):
            h = self._hist.setdefault(i, deque())
            h.append((t, p))
            while t - h[0][0] > self.window_s:
                h.popleft()
            if h[-1][0] - h[0][0] >= self.min_span * self.window_s:
                ts = np.array([a for a, _ in h])
                ps = np.array([b for _, b in h])
                tc = ts - ts.mean()
                v = tc @ (ps - ps.mean(0)) / (tc @ tc)
                s = float(np.linalg.norm(v))
                self._speed[i] = s if i not in self._speed else (1 - self.alpha) * self._speed[i] + self.alpha * s
                self._vel[i] = v
        for i in [i for i, h in self._hist.items() if t - h[-1][0] > self.stale_s]:
            del self._hist[i]
            self._speed.pop(i, None)
            self._vel.pop(i, None)
        return {i: self._speed.get(i, 0.0) for i in ids}

    def velocity(self, track_id: int) -> np.ndarray:
        """Last velocity (m/s, floor axes) of a track; zero if it has none yet."""
        return self._vel.get(track_id, np.zeros(2))

    def classify(self, speeds: dict[int, float]) -> dict[int, Motion]:
        return {i: self.thresholds.classify(s) for i, s in speeds.items()}
