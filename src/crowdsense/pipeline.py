"""The CrowdSense pipeline: video -> detector -> tracker -> floor -> speed and motion -> zone metrics -> level.

    crowdsense-run --source data/demo_videos/MOT20-01-raw.webm --output runs/pipeline/mot20-01.mp4 --log runs/pipeline/mot20-01.csv
    crowdsense-run --source 0 --camera configs/cameras/hall.yaml --show          # a camera, live
    crowdsense-run --source rtsp://... --show                                    # a stream; floor from the people

Without ``--camera`` the floor is estimated from the people in the first ``--calib-seconds`` (camera tilt and height
from their box sizes, ``geometry.estimate_camera_from_people``); ``--save-camera`` keeps the result as a camera YAML.
"""
from __future__ import annotations

import argparse
import csv
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from crowdsense.geometry import CameraConfig, estimate_camera_from_people, visible_floor_zone
from crowdsense.metrics import FrameMetrics, Level, MetricSmoother, Settings, compute_metrics
from crowdsense.motion import Motion, SpeedEstimator
from crowdsense.tracker import Tracker, remove_nested

LEVEL_BGR = {Level.OK: (143, 157, 42), Level.BUSY: (106, 196, 233), Level.CROWDED: (97, 162, 244),
             Level.CRITICAL: (70, 57, 230)}
MOTION_BGR = {Motion.STANDING: (220, 218, 168), Motion.WALKING: (240, 201, 76), Motion.RUNNING: (133, 37, 247)}


@dataclass
class Person:
    track_id: int
    box: np.ndarray            # xyxy pixels (Kalman-smoothed)
    xy: np.ndarray             # floor position, metres
    feet: np.ndarray           # foot point in the image (estimated from the head when the legs are hidden)
    from_head: bool
    speed: float               # m/s
    motion: Motion
    zone: str | None = None
    conflict: bool = False     # inside someone's personal radius
    local_density: float = 0.0


@dataclass
class FrameResult:
    t: float
    people: list[Person]
    zones: dict[str, FrameMetrics]   # smoothed metrics and level of each zone
    n_detections: int = 0
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def level(self) -> Level:
        return max((m.level for m in self.zones.values()), default=Level.OK)


class CrowdSense:
    """Everything after the detector, frame by frame. ``step(t, boxes, scores)`` with the detections of one frame
    (``t`` in seconds) returns the people with their tracks, floor positions and motion, and the level of each zone."""

    def __init__(self, camera: CameraConfig, settings: Settings | None = None, fps: float = 25.0,
                 det_threshold: float = 0.35, det_min_score: float = 0.1):
        self.camera, self.settings, self.fps = camera, settings or Settings(), fps
        self.zone_settings = {z.name: self.settings.for_zone(z.overrides) for z in camera.zones}
        self.det_threshold, self.det_min_score = det_threshold, det_min_score
        img_h = camera.image_size[1] if camera.image_size else None
        self.horizon_v = camera.model.horizon_v + 0.02 * img_h if camera.model is not None and img_h else -np.inf
        self.reset()

    def reset(self) -> None:
        m = self.settings.raw["motion"]
        self.tracker = Tracker(fps=self.fps, high=self.det_threshold, low=self.det_min_score,
                               new=self.det_threshold + 0.1)
        self.speeds = SpeedEstimator(m["window_s"], m["ema_alpha"], thresholds=self.settings.motion)
        self.smoother = MetricSmoother(self.settings.raw["smoothing_alpha"])

    def step(self, t: float, boxes, scores) -> FrameResult:
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float).reshape(-1)
        n = len(boxes)
        if self.settings.raw.get("remove_second_boxes", True) and n > 1:
            keep = remove_nested(boxes, scores)            # a half-hidden person boxed twice (whole and upper body)
            boxes, scores = boxes[keep], scores[keep]
        ids, tboxes = self.tracker.update(boxes, scores)
        return self.measure(t, ids, tboxes, n)

    def measure(self, t: float, ids, boxes, n_detections: int | None = None) -> FrameResult:
        """The part of ``step`` after the tracker, for people whose identities are already known: ``ids`` (N,) and
        ``boxes`` (N, 4). Used directly with annotated tracks to get reference levels."""
        ids, boxes = np.asarray(ids, int).reshape(-1), np.asarray(boxes, float).reshape(-1, 4)
        xy, feet, from_head = self.camera.place(boxes)
        usable = feet[:, 1] > self.horizon_v          # feet at the horizon cannot be placed on the floor
        speeds = self.speeds.update(t, ids[usable], xy[usable])
        people = [Person(int(i), b, p, f, bool(h), speeds.get(int(i), 0.0),
                         self.speeds.thresholds.classify(speeds.get(int(i), 0.0)))
                  for i, b, p, f, h in zip(ids, boxes, xy, feet, from_head)]
        zones = {}
        for z in self.camera.zones:
            inside = np.zeros(len(people), bool)
            if usable.any():
                inside[usable] = z.contains(xy[usable])
            idx = np.flatnonzero(inside)
            zs = self.zone_settings[z.name]
            m = compute_metrics(z.name, z.area_m2, xy[idx], [people[j].motion for j in idx], zs)
            for k, j in enumerate(idx):
                people[j].zone, people[j].conflict, people[j].local_density = z.name, bool(m.conflict[k]), m.local[k]
            zones[z.name] = self.smoother(m, zs)
        return FrameResult(t, people, zones, len(boxes) if n_detections is None else n_detections)


# ---------------------------------------------------------------------------------------------------------------------
# Video input


def open_source(source):
    """cv2.VideoCapture for a file, a camera number or a stream URL."""
    import cv2

    src = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {source}")
    return cap


class LatestFrameReader:
    """Reads a live source (camera or stream) in a background thread and keeps only the newest frame, so a slow
    pipeline skips frames instead of falling further and further behind."""

    def __init__(self, cap):
        self.cap, self.frame, self.seq, self.taken, self.ended = cap, None, 0, 0, False
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            ok, frame = self.cap.read()
            with self.cond:
                if not ok:
                    self.ended = True
                    self.cond.notify_all()
                    return
                self.frame, self.seq = frame, self.seq + 1
                self.cond.notify_all()

    def read(self, timeout: float = 10.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > self.taken or self.ended, timeout)
            if self.seq == self.taken:
                return False, None
            self.taken = self.seq
            return True, self.frame


def calibrate_from_video(cap, detector, seconds: float, fps: float, name: str = "auto"):
    """Camera and visible-floor zone estimated from the people in the first ``seconds`` of the video (5 samples per
    second). Returns the CameraConfig, a description and the frames read (to be processed afterwards)."""
    frames, pooled = [], []
    step = max(1, round(fps / 5))
    for i in range(max(1, int(seconds * fps))):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        if i % step == 0:
            b, s = detector(frame)
            pooled.append(b[s >= detector.threshold])
    if not frames:
        raise RuntimeError("no frames to estimate the floor from")
    h, w = frames[0].shape[:2]
    boxes = np.concatenate(pooled) if pooled else np.zeros((0, 4))
    cam, err, n = estimate_camera_from_people(boxes, (w, h))
    feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)
    feet = feet[feet[:, 1] > cam.horizon_v + 0.06 * h]
    zone = visible_floor_zone(cam, cam.homography().to_world(feet))
    config = CameraConfig(name, cam.homography(), [zone], fps, (w, h), model=cam)
    info = (f"floor estimated from {n} people: camera {cam.height_m:.1f} m high, {np.degrees(cam.tilt_rad):.0f} deg "
            f"down, head error {err:.0%} (assumed FOV {cam.hfov_deg:g} deg); zone {zone.area_m2:.0f} m2")
    return config, info, frames


# ---------------------------------------------------------------------------------------------------------------------
# Drawing


def draw_overlay(frame: np.ndarray, result: FrameResult, camera: CameraConfig, info: str = "") -> np.ndarray:
    """Zones tinted by level, people coloured by motion (grey outside the zones, red foot = too close), a panel
    with the metrics of each zone."""
    import cv2

    img = frame.copy()
    h, w = img.shape[:2]
    tint = img.copy()
    for z in camera.zones:
        poly = camera.homography.to_image(z.polygon)
        if camera.model is not None:   # keep the drawn zone below the horizon
            poly[:, 1] = np.maximum(poly[:, 1], camera.model.horizon_v + 2)
        pts = np.clip(poly, -10 * w, 10 * w).round().astype(np.int32)
        level = result.zones[z.name].level if z.name in result.zones else Level.OK
        cv2.fillPoly(tint, [pts], LEVEL_BGR[level])
        cv2.polylines(img, [pts], True, LEVEL_BGR[level], 2, cv2.LINE_AA)
    img = cv2.addWeighted(tint, 0.18, img, 0.82, 0)
    for p in result.people:
        x1, y1, x2, y2 = p.box.round().astype(int)
        colour = MOTION_BGR[p.motion] if p.zone else (150, 150, 150)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2 if p.motion is not Motion.STANDING else 1)
        fx, fy = p.feet.round().astype(int)
        cv2.circle(img, (fx, fy), 3, (60, 60, 255) if p.conflict else (255, 255, 255), -1, cv2.LINE_AA)
    rows = [(f"{n}: {m.level.name}", LEVEL_BGR[m.level],
             f"{m.count} people / {m.area_m2:.0f} m2 | density {m.density:.2f} | local {m.local_density:.1f} /m2 | "
             f"close {m.proximity:.0%} | occupancy {m.occupancy:.2f}") for n, m in result.zones.items()]
    panel_h = 16 + 30 * len(rows) + (22 if info else 0)
    cv2.rectangle(img, (0, 0), (min(w, 900), panel_h), (20, 20, 20), -1)
    for k, (head, colour, text) in enumerate(rows):
        y = 34 + 30 * k
        cv2.putText(img, head, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
        cv2.putText(img, text, (220, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    if info:
        cv2.putText(img, info, (10, panel_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------------------------------------------------
# Command line


LOG_FIELDS = ["frame", "t", "zone", "level", "drivers", "count", "density", "local_density", "proximity", "occupancy",
              "n_standing", "n_walking", "n_running", "detections", "tracks"]


def run(args) -> dict:
    import cv2

    from crowdsense.detector import GroundTruthDetector, TorchScriptDetector

    settings = Settings.load(args.settings) if args.settings else Settings()
    cap = open_source(args.source)
    live = str(args.source).isdigit() or "://" in str(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fps = fps if 1 <= fps <= 240 else 25.0
    if args.gt:
        detector = GroundTruthDetector(args.gt, scale=args.gt_scale)
    else:
        detector = TorchScriptDetector(args.detector, device=args.device, size=args.size or None)

    pending: list = []
    if args.camera:
        from crowdsense.geometry import load_camera

        camera = load_camera(args.camera)
        floor_info = f"floor from {args.camera}"
        size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if camera.image_size and all(size) and size != tuple(camera.image_size):
            floor_info += f" (made for {camera.image_size[0]}x{camera.image_size[1]} frames, rescaled to {size[0]}x{size[1]})"
            camera = camera.resized(size)
    else:
        calib_det = TorchScriptDetector(args.detector, device=args.device, size=args.size or None) if args.gt else detector
        camera, floor_info, pending = calibrate_from_video(cap, calib_det, args.calib_seconds, fps,
                                                           Path(str(args.source)).stem)
        if args.gt:
            detector.frame = 0  # the calibration frames are processed again below
        if args.save_camera:
            camera.save(args.save_camera)
            floor_info += f"; saved to {args.save_camera}"
    print(floor_info)
    pipe = CrowdSense(camera, settings, fps, detector.threshold, detector.min_score)

    reader = LatestFrameReader(cap) if live else None
    writer = log_file = log = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        log_file = open(args.log, "w", newline="")
        log = csv.DictWriter(log_file, LOG_FIELDS)
        log.writeheader()
    n, t_start, timing = 0, time.perf_counter(), {"detector": [], "pipeline": [], "drawing": []}
    levels = {lvl: 0 for lvl in Level}
    try:
        while not args.max_seconds or n < args.max_seconds * fps:
            if pending:
                ok, frame = True, pending.pop(0)
            else:
                ok, frame = reader.read() if reader else cap.read()
            if not ok:
                break
            t = (time.perf_counter() - t_start) if live else n / fps
            t0 = time.perf_counter()
            boxes, scores = detector(frame)
            t1 = time.perf_counter()
            res = pipe.step(t, boxes, scores)
            t2 = time.perf_counter()
            timing["detector"].append(t1 - t0)
            timing["pipeline"].append(t2 - t1)
            levels[res.level] += 1
            if log:
                for name, m in res.zones.items():
                    log.writerow({"frame": n, "t": round(t, 3), "zone": name, "level": m.level.name,
                                  "drivers": " ".join(m.drivers), "count": m.count, "density": round(m.density, 4),
                                  "local_density": round(m.local_density, 3), "proximity": round(m.proximity, 4),
                                  "occupancy": round(m.occupancy, 4), **{f"n_{k}": v for k, v in m.motions.items()},
                                  "detections": int((scores >= detector.threshold).sum()), "tracks": len(res.people)})
            if args.output or args.show:
                speed = (f"detector {1000 * np.median(timing['detector'][-50:]):.1f} ms | tracking, floor, metrics "
                         f"{1000 * np.median(timing['pipeline'][-50:]):.1f} ms | t {t:.1f} s")
                img = draw_overlay(frame, res, camera, speed)
                if writer is None and args.output:
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, img.shape[1::-1])
                if writer is not None:
                    writer.write(img)
                if args.show:
                    cv2.imshow("CrowdSense", img)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                timing["drawing"].append(time.perf_counter() - t2)
            n += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if log_file:
            log_file.close()
        if args.show:
            cv2.destroyAllWindows()
    total = sum(levels.values()) or 1
    summary = {"frames": n, "seconds": round(time.perf_counter() - t_start, 1),
               "detector_ms": round(1000 * float(np.median(timing["detector"])), 2) if timing["detector"] else None,
               "pipeline_ms": round(1000 * float(np.median(timing["pipeline"])), 2) if timing["pipeline"] else None,
               **{f"share_{lvl.name}": round(levels[lvl] / total, 3) for lvl in Level}}
    print(" | ".join(f"{k} {v}" for k, v in summary.items()))
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="crowdsense-run", description=__doc__.split("\n\n")[0])
    p.add_argument("--source", required=True, help="video file, camera number or stream URL")
    p.add_argument("--camera", help="camera YAML (homography and zones); without it the floor is estimated")
    p.add_argument("--settings", default="configs/settings.yaml", help="thresholds (default configs/settings.yaml)")
    p.add_argument("--detector", default="runs/detector/baseline", help="run folder with detector.torchscript.pt")
    p.add_argument("--size", type=int, default=0, help="detector input size in pixels (0 = from the model card)")
    p.add_argument("--gt", help="MOTChallenge gt.txt: use the annotated boxes instead of the detector")
    p.add_argument("--gt-scale", type=float, default=1.0, help="annotation pixels -> video pixels (0.5 for previews)")
    p.add_argument("--calib-seconds", type=float, default=4.0, help="footage used to estimate the floor")
    p.add_argument("--save-camera", help="save the estimated camera as a YAML")
    p.add_argument("--output", help="overlay video (.mp4)")
    p.add_argument("--log", help="CSV with the metrics of every zone in every frame")
    p.add_argument("--show", action="store_true", help="show the overlay in a window (q to stop)")
    p.add_argument("--max-seconds", type=float, default=0, help="stop after this much video (0 = all)")
    p.add_argument("--device", default="cuda")
    return p


def main(argv=None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
