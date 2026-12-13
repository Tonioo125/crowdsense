"""Floor geometry: image pixels <-> floor metres, zones and camera files.

The camera looks at a flat floor. A homography ``H`` maps image pixels ``(u, v)`` to floor coordinates ``(x, y)`` in
metres. It comes from one of:

- at least 4 floor points whose positions are known (``Homography.from_points``, ``scripts/calibrate.py``);
- a camera model: height above the floor, downward tilt and field of view (``PinholeCamera``);
- the people in view, when nothing is known about the camera (``estimate_camera_from_people``): standing people are
  about 1.70 m tall and look taller the closer they are, which fixes the tilt and the height (Hoiem et al. 2006).

With a camera model the floor axes are ``x`` across the image (to the right) and ``y`` away from the camera.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml


def _points(pts) -> np.ndarray:
    return np.asarray(pts, float).reshape(-1, 2)


def _normalise(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Hartley normalisation (centroid at 0, mean distance sqrt 2), which keeps the DLT well conditioned.
    c = pts.mean(0)
    d = np.sqrt(((pts - c) ** 2).sum(1)).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]]), (pts - c) * s


class Homography:
    """Image pixels -> floor metres (``H``) and back (``H_inv``)."""

    def __init__(self, H):
        H = np.asarray(H, float)
        if H.shape != (3, 3):
            raise ValueError(f"a homography is a 3x3 matrix, got shape {H.shape}")
        self.H = H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H
        self.H_inv = np.linalg.inv(self.H)

    @classmethod
    def from_points(cls, image_points, world_points) -> "Homography":
        """Least-squares fit (normalised DLT) from >= 4 pairs of image pixels and floor positions (metres)."""
        img, wld = _points(image_points), _points(world_points)
        if len(img) != len(wld):
            raise ValueError(f"{len(img)} image points but {len(wld)} world points")
        if len(img) < 4:
            raise ValueError(f"a homography needs at least 4 point pairs, got {len(img)}")
        Ti, a = _normalise(img)
        Tw, b = _normalise(wld)
        rows = []
        for (u, v), (x, y) in zip(a, b):
            rows.append([-u, -v, -1, 0, 0, 0, x * u, x * v, x])
            rows.append([0, 0, 0, -u, -v, -1, y * u, y * v, y])
        _, sv, vt = np.linalg.svd(np.asarray(rows))
        if sv[-2] < 1e-9 * sv[0]:
            raise ValueError("the points are degenerate (three or more on one line?)")
        return cls(np.linalg.inv(Tw) @ vt[-1].reshape(3, 3) @ Ti)

    @staticmethod
    def apply(M: np.ndarray, pts) -> np.ndarray:
        p = _points(pts)
        q = np.c_[p, np.ones(len(p))] @ M.T
        return q[:, :2] / q[:, 2:3]

    def to_world(self, image_points) -> np.ndarray:
        return self.apply(self.H, image_points)

    def to_image(self, world_points) -> np.ndarray:
        return self.apply(self.H_inv, world_points)

    def reprojection_error(self, image_points, world_points) -> float:
        """Mean distance (metres) between the mapped image points and their known floor positions."""
        return float(np.linalg.norm(self.to_world(image_points) - _points(world_points), axis=1).mean())


def foot_points(boxes) -> np.ndarray:
    """Bottom centre of each ``xyxy`` box: where the person stands."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], axis=1)


def polygon_area(polygon) -> float:
    p = _points(polygon)
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def points_in_polygon(points, polygon) -> np.ndarray:
    """Even-odd rule: True for each point inside the polygon."""
    p, poly = _points(points), _points(polygon)
    if not len(p):
        return np.zeros(0, bool)
    x, y = p[:, :1], p[:, 1:]
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    crosses = ((y0 > y) != (y1 > y)) & (x < x_cross)
    return crosses.sum(1) % 2 == 1


@dataclass
class Zone:
    """A floor area (polygon in metres) with its own metrics; ``overrides`` change the settings for this zone."""

    name: str
    polygon: np.ndarray
    overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        self.polygon = _points(self.polygon)
        self.overrides = dict(self.overrides or {})

    @property
    def area_m2(self) -> float:
        return polygon_area(self.polygon)

    def contains(self, points) -> np.ndarray:
        return points_in_polygon(points, self.polygon)


@dataclass
class PinholeCamera:
    """Pinhole camera ``height_m`` above a flat floor, tilted down by ``tilt_rad``, no roll."""

    image_size: tuple[int, int]
    height_m: float
    tilt_rad: float
    hfov_deg: float = 60.0

    @property
    def f(self) -> float:
        return (self.image_size[0] / 2) / np.tan(np.radians(self.hfov_deg) / 2)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.image_size[0] / 2], [0, self.f, self.image_size[1] / 2], [0, 0, 1.0]])

    def plane(self, z: float = 0.0) -> np.ndarray:
        """3x3 map from (x, y, 1) on the horizontal plane ``z`` metres above the floor to image pixels."""
        s, c, d = np.sin(self.tilt_rad), np.cos(self.tilt_rad), self.height_m - z
        return self.K @ np.array([[1, 0, 0], [0, -s, d * c], [0, c, d * s]])

    @property
    def horizon_v(self) -> float:
        """Image row of the horizon (the floor is below it)."""
        return self.image_size[1] / 2 - self.f * np.tan(self.tilt_rad)

    def homography(self, z: float = 0.0) -> Homography:
        """Image -> the plane ``z`` metres above the floor (0 = the floor itself)."""
        return Homography(np.linalg.inv(self.plane(z)))

    def to_dict(self) -> dict:
        return {"height_m": float(self.height_m), "tilt_deg": float(np.degrees(self.tilt_rad)),
                "hfov_deg": float(self.hfov_deg)}


def upright_people(boxes, img_h: float) -> np.ndarray:
    """People probably standing upright and fully in view: tall, narrow boxes that do not touch the top or bottom."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return (bh / np.maximum(bw, 1) >= 1.8) & (b[:, 1] > 3) & (b[:, 3] < img_h - 3) & (bh >= 12)


def estimate_camera_from_people(boxes, image_size, person_height_m: float = 1.70, hfov_deg: float = 60.0,
                                min_people: int = 10, occluded: float = 0.10):
    """Tilt and height of the camera from boxes of standing people (pooled over a few seconds of video).

    In a crowd many people are partly hidden, mostly their legs: their boxes end above their feet, so they look
    shorter and further away than they are, which flattens the fitted tilt and makes far distances much too large.
    Hiding can only make people look shorter, so people more than ``occluded`` (share of their height) shorter than
    the fit predicts are dropped and the fit is repeated (one-sided trimming; 0 turns it off).

    Returns ``(camera, head_error, n_used)``: the median error of the predicted head row, relative to the box
    height, over the people used. Raises ``ValueError`` when there are too few usable people.
    """
    from scipy.optimize import least_squares

    w, h = image_size
    b = np.asarray(boxes, float).reshape(-1, 4)
    b = b[upright_people(b, h)]
    if len(b) < min_people:
        raise ValueError(f"only {len(b)} upright, fully visible people found, {min_people} needed")
    feet, top, bh = foot_points(b), b[:, 1], b[:, 3] - b[:, 1]
    a, c = np.polyfit(feet[:, 1], bh, 1)  # box height = a * foot row + c
    if a <= 0:
        raise ValueError("people do not look taller closer to the camera")
    f = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
    p0 = [float(np.clip(np.arctan2(h / 2 + c / a, f), -0.15, 1.3)), float(np.log(np.clip(person_height_m / a, 0.5, 80)))]

    def residuals(p, use=slice(None)):
        cam = PinholeCamera((w, h), float(np.exp(p[1])), p[0], hfov_deg)
        floor = Homography.apply(np.linalg.inv(cam.plane(0.0)), feet[use])
        return (Homography.apply(cam.plane(person_height_m), floor)[:, 1] - top[use]) / bh[use]  # head row there

    fit = dict(loss="soft_l1", f_scale=0.1, bounds=([-0.2, np.log(0.3)], [1.4, np.log(100.0)]))
    sol = least_squares(residuals, p0, **fit)
    use = np.ones(len(b), bool)
    for _ in range(4 if occluded > 0 else 0):
        keep = residuals(sol.x) > -occluded          # negative: the box is shorter than a person there
        if keep.sum() < min_people or (keep == use).all():
            break
        use = keep
        sol = least_squares(residuals, sol.x, args=(use,), **fit)
    cam = PinholeCamera((w, h), float(np.exp(sol.x[1])), float(sol.x[0]), hfov_deg)
    return cam, float(np.median(np.abs(residuals(sol.x, use)))), int(use.sum())


def visible_floor_zone(camera: PinholeCamera, people_xy=None, max_m_per_px: float = 0.15, max_depth_m: float = 40.0,
                       name: str = "visible floor") -> Zone:
    """The floor seen from the bottom of the image up to a little beyond most people (90th percentile of their
    distance), but only as far as one pixel covers at most ``max_m_per_px`` of floor: beyond that, distances between
    people cannot be measured."""
    w, h = camera.image_size
    hom = camera.homography()
    v_limit = camera.horizon_v + 0.06 * h
    rows = np.arange(h - 1.0, max(v_limit, 1.0), -1.0)
    depth = hom.to_world(np.c_[np.full(len(rows), w / 2), rows])[:, 1]
    coarse = np.flatnonzero(np.abs(np.diff(depth)) > max_m_per_px)
    far = depth[coarse[0]] if len(coarse) else depth[-1]
    people = _points(people_xy if people_xy is not None else np.zeros((0, 2)))
    if len(people):
        far = min(far, 1.15 * np.quantile(people[:, 1], 0.9) + 1.0)
    far = min(far, max_depth_m)
    v_far = float(np.clip(hom.to_image([[0.0, far]])[0, 1], max(v_limit, 0.0), h - 1))
    corners = np.array([[0, v_far], [w, v_far], [w, h], [0, h]], float)
    return Zone(name, hom.to_world(corners))


@dataclass
class CameraConfig:
    """A camera: its homography (image -> floor), its zones and, if known, its camera model."""

    name: str
    homography: Homography
    zones: list[Zone] = field(default_factory=list)
    fps: float | None = None
    image_size: tuple[int, int] | None = None
    calibration: dict | None = None
    model: PinholeCamera | None = None

    def place(self, boxes, short: float = 0.15):
        """Floor position of each person: from the foot point or, when the camera model is known and the box is more
        than ``short`` shorter than a standing person there (legs hidden or cut off), from the head.

        Returns ``(xy, feet_px, from_head)``."""
        b = np.asarray(boxes, float).reshape(-1, 4)
        feet = foot_points(b)
        xy, from_head = self.homography.to_world(feet), np.zeros(len(b), bool)
        if self.model is not None and len(b):
            heads = np.c_[feet[:, 0], b[:, 1]]
            ok = heads[:, 1] > self.model.horizon_v + 2
            xy_head = self.model.homography(1.70).to_world(heads[ok])
            v_feet = self.homography.to_image(xy_head)[:, 1]  # feet of a 1.70 m person with this head
            short_box = b[ok, 3] < v_feet - short * (v_feet - b[ok, 1])
            idx = np.flatnonzero(ok)[short_box]
            xy[idx], feet[idx, 1], from_head[idx] = xy_head[short_box], v_feet[short_box], True
        return xy, feet, from_head

    def resized(self, image_size) -> "CameraConfig":
        """The same camera for frames of another size, e.g. a half-size preview or stream of the calibrated camera.
        Only resizing is allowed, not cropping: the aspect ratio must stay the same."""
        if self.image_size is None or tuple(image_size) == tuple(self.image_size):
            return self
        (w0, h0), (w, h) = self.image_size, image_size
        if abs((w0 / h0) / (w / h) - 1) > 0.02:
            raise ValueError(f"camera {self.name} is calibrated for {w0}x{h0} frames, not {w}x{h} (another aspect "
                             "ratio): calibrate this video")
        to_old = np.diag([w0 / w, h0 / h, 1.0])  # new pixels -> calibrated pixels
        cal = None
        if self.calibration:
            cal = dict(self.calibration)
            cal["image_points"] = (np.asarray(cal["image_points"], float) / [w0 / w, h0 / h]).tolist()
        model = None
        if self.model is not None:
            model = PinholeCamera((w, h), self.model.height_m, self.model.tilt_rad, self.model.hfov_deg)
        return CameraConfig(self.name, Homography(self.homography.H @ to_old), self.zones, self.fps, (int(w), int(h)),
                            cal, model)

    def to_dict(self) -> dict:
        d = {"name": self.name}
        if self.fps is not None:
            d["fps"] = self.fps
        if self.image_size is not None:
            d["image_size"] = [int(v) for v in self.image_size]
        d["homography"] = self.homography.H.tolist()
        if self.calibration:
            d["calibration"] = {k: np.asarray(v, float).tolist() for k, v in self.calibration.items()}
        if self.model is not None:
            d["model"] = self.model.to_dict()
        d["zones"] = [{"name": z.name, "polygon": z.polygon.tolist(), **({"overrides": z.overrides} if z.overrides
                                                                       else {})} for z in self.zones]
        return d

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=None))


def load_camera(path) -> CameraConfig:
    """Read a camera YAML: a ``homography``, or ``calibration`` point pairs, or a camera ``model``; plus zones."""
    cfg = yaml.safe_load(Path(path).read_text())
    size = tuple(cfg["image_size"]) if cfg.get("image_size") else None
    model = None
    if cfg.get("model"):
        m = cfg["model"]
        if size is None:
            raise ValueError("a camera model needs image_size")
        model = PinholeCamera(size, m["height_m"], np.radians(m["tilt_deg"]), m.get("hfov_deg", 60.0))
    cal = cfg.get("calibration")
    if cfg.get("homography") is not None:
        hom = Homography(cfg["homography"])
    elif cal:
        hom = Homography.from_points(cal["image_points"], cal["world_points"])
    elif model is not None:
        hom = model.homography()
    else:
        raise ValueError(f"{path}: give a homography, calibration points or a camera model")
    zones = [Zone(z["name"], z["polygon"], z.get("overrides") or {}) for z in cfg.get("zones") or []]
    return CameraConfig(cfg.get("name", Path(path).stem), hom, zones, cfg.get("fps"), size, cal, model)
