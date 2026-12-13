"""Crowd metrics per zone and the crowd level (OK, BUSY, CROWDED, CRITICAL).

For the people inside a zone (floor positions in metres and their motion):

- **density**: people per m² of the zone;
- **local density**: the density around each person (Gaussian kernel of radius ``local_density.radius``, Helbing et
  al. 2007), summarised by its ``local_density.quantile`` over the people of the zone. Unlike the zone average it
  shows a packed spot inside a large, mostly empty zone;
- **proximity**: the share of people inside someone's personal radius (larger for walking and running people). With
  ``proximity_min_local_density`` > 0 only people in a spot at least that dense count, so that groups walking
  together in open space are not taken for crowding;
- **occupancy**: the floor space the people need (by motion) divided by the zone area.

Each metric has lower bounds for BUSY, CROWDED and CRITICAL in ``levels``; the zone level is the worst of them. Zones
with fewer than ``min_people`` are always OK.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from enum import IntEnum
from pathlib import Path

import numpy as np
import yaml

from crowdsense.motion import Motion, MotionThresholds

DEFAULTS: dict = {
    "motion": {"walking": 0.3, "running": 2.2, "window_s": 1.0, "ema_alpha": 0.4},
    "personal_space": {
        "standing": {"area": 0.75, "radius": 0.5},
        "walking": {"area": 2.3, "radius": 0.8},
        "running": {"area": 4.0, "radius": 1.2},
    },
    "levels": {
        "density": [1.5, 3.0, 4.5],
        "proximity": [0.3, 0.5, 0.7],
        "occupancy": [0.6, 0.9, 1.2],
        "local_density": [2.0, 3.5, 5.0],
    },
    "local_density": {"radius": 0.7, "quantile": 0.9},
    "proximity_min_local_density": 0.0,
    "remove_second_boxes": True,
    "min_people": 3,
    "smoothing_alpha": 0.3,
}

METRICS = ("density", "local_density", "proximity", "occupancy")


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


class Settings:
    """The thresholds of ``configs/settings.yaml`` on top of ``DEFAULTS`` (``raw`` holds the merged dict)."""

    def __init__(self, raw: dict | None = None):
        self.raw = _merge(DEFAULTS, raw or {})

    @classmethod
    def load(cls, path) -> "Settings":
        return cls(yaml.safe_load(Path(path).read_text()) or {})

    def for_zone(self, overrides: dict | None) -> "Settings":
        """These settings with a zone's ``overrides`` applied (self is not changed)."""
        return Settings(_merge(self.raw, overrides or {})) if overrides else self

    @property
    def motion(self) -> MotionThresholds:
        return MotionThresholds.from_settings(self.raw)


class Level(IntEnum):
    OK = 0
    BUSY = 1
    CROWDED = 2
    CRITICAL = 3


@dataclass
class FrameMetrics:
    zone: str
    area_m2: float
    count: int
    density: float
    proximity: float
    occupancy: float
    local_density: float
    level: Level
    drivers: list[str] = field(default_factory=list)
    motions: dict[str, int] = field(default_factory=dict)
    conflict: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))   # per person: inside someone's radius
    local: np.ndarray = field(default_factory=lambda: np.zeros(0))            # per person: local density

    def values(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in METRICS}


def level_of(value: float, bounds) -> int:
    return int(sum(value >= b for b in bounds))


def level_and_drivers(values: dict[str, float], count: int, settings: Settings) -> tuple[Level, list[str]]:
    """The worst level over the metrics that have thresholds, and the metrics that reach it."""
    by = {k: level_of(v, settings.raw["levels"][k]) for k, v in values.items() if k in settings.raw["levels"]}
    lvl = max(by.values(), default=0) if count >= settings.raw["min_people"] else 0
    return Level(lvl), [k for k, v in by.items() if v == lvl and lvl > 0]


def local_densities(points: np.ndarray, radius: float) -> np.ndarray:
    """Density (people/m²) around each person: sum over everyone (themselves included) of a Gaussian kernel
    exp(-d²/R²) / (pi R²), which integrates to one person."""
    n = len(points)
    if n == 0:
        return np.zeros(0)
    d2 = ((points[:, None, :] - points[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / radius**2).sum(1) / (np.pi * radius**2)


def compute_metrics(zone: str, area_m2: float, points, motions, settings: Settings) -> FrameMetrics:
    """Metrics and level of one zone for one frame. ``points``: (N, 2) floor positions in metres of the people inside
    the zone; ``motions``: their ``Motion`` (or "standing" / "walking" / "running")."""
    raw = settings.raw
    pts = np.asarray(points, float).reshape(-1, 2)
    kinds = [Motion(m).value for m in motions]
    n = len(pts)
    ps = raw["personal_space"]
    local = local_densities(pts, raw["local_density"]["radius"])
    conflict = np.zeros(n, bool)
    if n >= 2:
        radius = np.array([ps[k]["radius"] for k in kinds])
        d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        conflict = (d < radius[None, :]).any(1)          # person i is inside the radius of some j
        conflict &= local >= raw["proximity_min_local_density"]
    values = {
        "density": n / area_m2 if area_m2 > 0 else 0.0,
        "local_density": float(np.quantile(local, raw["local_density"]["quantile"])) if n else 0.0,
        "proximity": float(conflict.mean()) if n >= 2 else 0.0,
        "occupancy": sum(ps[k]["area"] for k in kinds) / area_m2 if area_m2 > 0 else 0.0,
    }
    level, drivers = level_and_drivers(values, n, settings)
    return FrameMetrics(zone, area_m2, n, level=level, drivers=drivers,
                        motions={m.value: kinds.count(m.value) for m in Motion}, conflict=conflict, local=local,
                        **values)


class MetricSmoother:
    """EMA of the metrics of each zone across frames; the level is taken again from the smoothed values, so that a
    single bad frame does not flip it."""

    def __init__(self, alpha: float = 0.3):
        self.alpha, self.state = alpha, {}

    def __call__(self, m: FrameMetrics, settings: Settings) -> FrameMetrics:
        prev = self.state.get(m.zone)
        cur = {k: v if prev is None else (1 - self.alpha) * prev[k] + self.alpha * v for k, v in m.values().items()}
        self.state[m.zone] = cur
        level, drivers = level_and_drivers(cur, m.count, settings)
        return replace(m, level=level, drivers=drivers, **cur)

    def reset(self) -> None:
        self.state.clear()
