#!/usr/bin/env python
"""Camera calibration for CrowdSense: image pixels -> floor metres, saved as a camera YAML with zones.

    # 1. From measured floor points: at least 4 (better 6+) points whose positions you measured with a tape,
    #    floor tiles or a floor plan
    python scripts/calibrate.py points --points hall_points.csv --image hall.jpg --out configs/cameras/hall.yaml \\
        --zone "concourse: 0,0 6,0 6,7 0,7" --zone "gate: 1.5,7 4.5,7 4.5,10 1.5,10"

    # 2. From the people in a video, without measuring anything (assumes 1.70 m tall people, 60 deg field of view)
    python scripts/calibrate.py people --source data/demo_videos/MOT20-01-raw.webm --out configs/cameras/demo.yaml

    # 3. Check a camera against measured distances (target: every distance within +-10 %)
    python scripts/calibrate.py check --camera configs/cameras/hall.yaml --pairs hall_check.csv --image hall.jpg

CSV files (lines starting with # are skipped):
    points: u,v,x,y            pixel column and row of a floor point, and its floor position in metres
    pairs:  u1,v1,u2,v2,metres two floor points in the image and their measured distance (optional label column)
Measure the check distances separately from the calibration points, and across the whole area you will use.

Every mode also draws a 1 m floor grid, the zones and the points over --image (or the first video frame), saved
next to the YAML as <name>.png. If the grid looks like a regular floor grid lying on the floor, the calibration is
right; if it bends away or the squares grow and shrink unevenly, it is not.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crowdsense.geometry import (CameraConfig, Homography, Zone, estimate_camera_from_people, load_camera,  # noqa: E402
                                 visible_floor_zone)

TOLERANCE = 0.10


def read_csv(path, columns) -> tuple[np.ndarray, list[dict]]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(line for line in f if line.strip() and not line.lstrip().startswith("#")))
    missing = [c for c in columns if rows and c not in rows[0]]
    if not rows or missing:
        raise SystemExit(f"{path}: needs the columns {','.join(columns)}" + (f" (missing {missing})" if rows else ""))
    return np.array([[float(r[c]) for c in columns] for r in rows]), rows


def parse_zone(text: str) -> Zone:
    name, sep, pts = text.partition(":")
    try:
        poly = [[float(v) for v in p.split(",")] for p in pts.split()]
    except ValueError:
        poly = []
    if not sep or len(poly) < 3 or any(len(p) != 2 for p in poly):
        raise argparse.ArgumentTypeError(f'a zone is "name: x1,y1 x2,y2 x3,y3 ..." in metres, got "{text}"')
    return Zone(name.strip(), poly)


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Monotone chain; the default zone is the area spanned by the calibration points."""
    p = sorted(map(tuple, np.round(pts, 6)))
    if len(p) < 3:
        return np.asarray(p)

    def turn(o, a, b):   # z of the 2-D cross product (a - o) x (b - o); > 0 for a left turn
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(points):
        out = []
        for q in points:
            while len(out) >= 2 and turn(out[-2], out[-1], q) <= 0:
                out.pop()
            out.append(q)
        return out

    lower, upper = half(p), half(p[::-1])
    return np.asarray(lower[:-1] + upper[:-1])


def leave_one_out(img: np.ndarray, world: np.ndarray) -> np.ndarray | None:
    """Floor error (metres) of each calibration point when the homography is fitted without it: an honest error
    estimate when no separate check distances are available. Needs at least 5 points."""
    if len(img) < 5:
        return None
    errors = []
    for k in range(len(img)):
        keep = np.arange(len(img)) != k
        try:
            hom = Homography.from_points(img[keep], world[keep])
        except ValueError:
            errors.append(np.nan)
            continue
        errors.append(float(np.linalg.norm(hom.to_world(img[k:k + 1])[0] - world[k])))
    return np.asarray(errors)


def read_frame(path_or_source):
    import cv2

    if path_or_source is None:
        return None
    if Path(str(path_or_source)).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        img = cv2.imread(str(path_or_source))
        if img is None:
            raise SystemExit(f"cannot read {path_or_source}")
        return img
    from crowdsense.pipeline import open_source

    cap = open_source(path_or_source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read a frame from {path_or_source}")
    return frame


def project(camera: CameraConfig, world: np.ndarray, image_size) -> tuple[np.ndarray, np.ndarray]:
    """Floor points -> pixels, with a mask of the points in front of the camera and below the horizon."""
    w, h = image_size
    Hinv = camera.homography.H_inv
    q = np.c_[world, np.ones(len(world))] @ Hinv.T
    ref = camera.homography.to_world([[w / 2, h - 1]])[0]          # a floor point surely in view
    sign = np.sign((Hinv @ np.r_[ref, 1.0])[2])
    ok = (np.sign(q[:, 2]) == sign) & (np.abs(q[:, 2]) > 1e-12)
    uv = np.where(ok[:, None], q[:, :2] / np.where(ok, q[:, 2], 1.0)[:, None], 0.0)
    if camera.model is not None:
        ok &= uv[:, 1] > camera.model.horizon_v + 2
    ok &= np.all(np.abs(uv) < 20 * max(w, h), axis=1)
    return uv, ok


def draw_floor(frame, camera: CameraConfig, pairs=None, step: float = 1.0):
    """1 m floor grid, zones, calibration points (circle = clicked, cross = where the fit puts them) and check
    distances, over a frame."""
    import cv2

    img = frame.copy()
    h, w = img.shape[:2]
    pts = [z.polygon for z in camera.zones]
    if camera.calibration:
        pts.append(np.asarray(camera.calibration["world_points"], float))
    pts = np.concatenate(pts) if pts else camera.homography.to_world([[0, h - 1], [w, h - 1], [w / 2, h / 2]])
    (x0, y0), (x1, y1) = np.floor(pts.min(0)) - 2, np.ceil(pts.max(0)) + 2
    x0, x1 = max(x0, -60), min(x1, 60)
    y0, y1 = max(y0, -60), min(y1, 80)

    def polyline(world, colour, thick):
        uv, ok = project(camera, world, (w, h))
        for a in range(len(world) - 1):
            if ok[a] and ok[a + 1]:
                cv2.line(img, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[a + 1]).astype(int)), colour,
                         thick, cv2.LINE_AA)

    t = np.linspace(0, 1, 120)
    for x in np.arange(x0, x1 + 1e-9, step):
        polyline(np.c_[np.full_like(t, x), y0 + t * (y1 - y0)], (255, 255, 255) if x % 5 else (0, 215, 255), 1)
    for y in np.arange(y0, y1 + 1e-9, step):
        polyline(np.c_[x0 + t * (x1 - x0), np.full_like(t, y)], (255, 255, 255) if y % 5 else (0, 215, 255), 1)
    for z in camera.zones:
        ring = np.r_[z.polygon, z.polygon[:1]]
        dense = np.concatenate([a + t[:, None] * (b - a) for a, b in zip(ring[:-1], ring[1:])])
        polyline(dense, (80, 200, 60), 3)
        uv, ok = project(camera, z.polygon.mean(0, keepdims=True), (w, h))
        if ok[0]:
            cv2.putText(img, f"{z.name} {z.area_m2:.0f} m2", tuple(np.round(uv[0]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 200, 60), 2, cv2.LINE_AA)
    if camera.calibration:
        ip = np.asarray(camera.calibration["image_points"], float)
        fit, ok = project(camera, np.asarray(camera.calibration["world_points"], float), (w, h))
        for k, p in enumerate(ip):
            cv2.circle(img, tuple(np.round(p).astype(int)), 8, (60, 60, 255), 2, cv2.LINE_AA)
            if ok[k]:
                cv2.drawMarker(img, tuple(np.round(fit[k]).astype(int)), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
    for (u1, v1, u2, v2, true, est, label) in pairs or []:
        colour = (90, 200, 90) if abs(est / true - 1) <= TOLERANCE else (60, 60, 255)
        a, b = (int(round(u1)), int(round(v1))), (int(round(u2)), int(round(v2)))
        cv2.line(img, a, b, colour, 2, cv2.LINE_AA)
        cv2.putText(img, f"{label}{true:.2f} m -> {est:.2f} m ({est / true - 1:+.0%})",
                    ((a[0] + b[0]) // 2 + 6, (a[1] + b[1]) // 2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2,
                    cv2.LINE_AA)
    return img


def save(config: CameraConfig, out: Path, header: str, frame=None, pairs=None) -> None:
    config.save(out)
    out.write_text("".join(f"# {line}\n" if line else "#\n" for line in header.splitlines()) + out.read_text())
    print(f"saved {out}")
    if frame is not None:
        import cv2

        png = out.with_suffix(".png")
        cv2.imwrite(str(png), draw_floor(frame, config, pairs))
        print(f"drew the floor grid on {png}")


def cmd_points(args) -> None:
    data, _ = read_csv(args.points, ["u", "v", "x", "y"])
    img_pts, world = data[:, :2], data[:, 2:]
    hom = Homography.from_points(img_pts, world)
    fit = float(np.linalg.norm(hom.to_world(img_pts) - world, axis=1).max())
    loo = leave_one_out(img_pts, world)
    frame = read_frame(args.image)
    size = (frame.shape[1], frame.shape[0]) if frame is not None else None
    zones = args.zone or [Zone("calibrated area", convex_hull(world))]
    out = Path(args.out)
    config = CameraConfig(args.name or out.stem, hom, zones, args.fps, size,
                          {"image_points": img_pts, "world_points": world})
    print(f"{len(world)} points: largest fit error {fit:.3f} m" + (f", leave-one-out error median {np.nanmedian(loo):.2f} m, "
                                                                     f"max {np.nanmax(loo):.2f} m" if loo is not None else
                                                                     " (5+ points give a leave-one-out error too)"))
    if len(world) == 4:
        print("note: 4 points always fit exactly, so the fit error says nothing; check with measured distances")
    header = (f"{config.name}: calibrated from {len(world)} measured floor points ({Path(args.points).name}) with "
              f"scripts/calibrate.py.\nLargest fit error {fit:.3f} m" +
              (f", leave-one-out error median {np.nanmedian(loo):.2f} m." if loo is not None else "."))
    save(config, out, header, frame)


def cmd_people(args) -> None:
    import cv2

    from crowdsense.pipeline import open_source

    cap = open_source(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fps = fps if 1 <= fps <= 240 else 25.0
    step = max(1, round(fps / 5))
    if args.gt:
        from crowdsense.detector import read_mot_gt

        gt, detector = read_mot_gt(args.gt), None
    else:
        from crowdsense.detector import TorchScriptDetector

        gt, detector = None, TorchScriptDetector(args.detector, device=args.device)
    first, pooled = None, []
    for i in range(max(1, int(args.seconds * fps))):
        ok, frame = cap.read()
        if not ok:
            break
        first = frame if first is None else first
        if i % step:
            continue
        if gt is not None:
            pooled.append(gt.get(i + 1, np.zeros((0, 6)))[:, 1:5] * args.gt_scale)
        else:
            b, s = detector(frame)
            pooled.append(b[s >= detector.threshold])
    cap.release()
    if first is None:
        raise SystemExit(f"cannot read {args.source}")
    h, w = first.shape[:2]
    boxes = np.concatenate(pooled) if pooled else np.zeros((0, 4))
    try:
        cam, err, n = estimate_camera_from_people(boxes, (w, h), args.person_height, args.hfov)
    except ValueError as e:
        raise SystemExit(f"cannot estimate the camera: {e}. Use more --seconds, or measured points instead")
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    feet = feet[feet[:, 1] > cam.horizon_v + 0.06 * h]
    zone = visible_floor_zone(cam, cam.homography().to_world(feet))
    out = Path(args.out)
    config = CameraConfig(args.name or out.stem, cam.homography(), [zone], fps, (w, h), model=cam)
    print(f"camera {cam.height_m:.2f} m above the floor, tilted {np.degrees(cam.tilt_rad):.1f} deg down "
          f"(from {n} standing people, median head error {err:.0%}); zone {zone.area_m2:.0f} m2")
    header = (f"{config.name}: NOT MEASURED. Camera height and tilt estimated from {n} standing people in the first "
              f"{args.seconds:g} s of\n{Path(str(args.source)).name} ({'annotated boxes' if gt is not None else 'detector'}"
              f"), assuming people are {args.person_height:.2f} m tall and a {args.hfov:g} deg horizontal\nfield of view; "
              f"median head error {err:.0%}. Distances can be off by 10-20 %: check with measured distances if you can.")
    save(config, out, header, first)


def cmd_check(args) -> None:
    camera = load_camera(args.camera)
    frame = read_frame(args.image)
    if frame is not None and camera.image_size and (frame.shape[1], frame.shape[0]) != tuple(camera.image_size):
        camera = camera.resized((frame.shape[1], frame.shape[0]))
    data, rows = read_csv(args.pairs, ["u1", "v1", "u2", "v2", "metres"])
    a, b = camera.homography.to_world(data[:, 0:2]), camera.homography.to_world(data[:, 2:4])
    est = np.linalg.norm(a - b, axis=1)
    rel = est / data[:, 4] - 1
    labels = [(r.get("label") or f"pair {k + 1}").strip() for k, r in enumerate(rows)]
    width = max(len(s) for s in labels)
    print(f"{'':{width}}  measured   camera   error")
    for lab, true, e, r in zip(labels, data[:, 4], est, rel):
        print(f"{lab:{width}}  {true:7.2f} m {e:7.2f} m  {r:+6.1%}  {'ok' if abs(r) <= args.tolerance else 'TOO FAR OFF'}")
    n_ok = int((np.abs(rel) <= args.tolerance).sum())
    verdict = "PASS" if n_ok == len(rel) else "FAIL"
    print(f"{verdict}: {n_ok}/{len(rel)} distances within +-{args.tolerance:.0%}; mean error {np.abs(rel).mean():.1%}, "
          f"largest {np.abs(rel).max():.1%}, bias {rel.mean():+.1%}")
    if frame is not None:
        import cv2

        out = Path(args.out) if args.out else Path(args.camera).with_name(Path(args.camera).stem + "_check.png")
        pairs = [(*d[:4], d[4], e, f"{lab}: ") for d, e, lab in zip(data, est, labels)]
        cv2.imwrite(str(out), draw_floor(frame, camera, pairs))
        print(f"drew the distances on {out}")
    sys.exit(0 if verdict == "PASS" else 1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("points", help="homography from measured floor points")
    a.add_argument("--points", required=True, help="CSV u,v,x,y")
    a.add_argument("--image", help="a frame of the camera (for the image size and the grid drawing)")
    a.add_argument("--zone", action="append", type=parse_zone, help='"name: x1,y1 x2,y2 ..." in metres; repeat')
    a.add_argument("--fps", type=float)
    a.add_argument("--name")
    a.add_argument("--out", required=True, help="camera YAML to write")
    a.set_defaults(func=cmd_points)
    b = sub.add_parser("people", help="camera height and tilt from the people in a video")
    b.add_argument("--source", required=True, help="video file, camera number or stream URL")
    b.add_argument("--seconds", type=float, default=8.0, help="footage to pool people from")
    b.add_argument("--detector", default=str(ROOT / "runs/detector/baseline"))
    b.add_argument("--gt", help="MOTChallenge gt.txt: use the annotated boxes instead of the detector")
    b.add_argument("--gt-scale", type=float, default=1.0, help="annotation pixels -> video pixels")
    b.add_argument("--person-height", type=float, default=1.70, help="average height of the people, metres")
    b.add_argument("--hfov", type=float, default=60.0, help="horizontal field of view of the camera, degrees")
    b.add_argument("--device", default="cuda")
    b.add_argument("--name")
    b.add_argument("--out", required=True, help="camera YAML to write")
    b.set_defaults(func=cmd_people)
    c = sub.add_parser("check", help="compare a camera with measured distances")
    c.add_argument("--camera", required=True)
    c.add_argument("--pairs", required=True, help="CSV u1,v1,u2,v2,metres[,label]")
    c.add_argument("--image", help="a frame to draw the distances on")
    c.add_argument("--tolerance", type=float, default=TOLERANCE)
    c.add_argument("--out", help="drawing (default: next to the camera YAML)")
    c.set_defaults(func=cmd_check)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
