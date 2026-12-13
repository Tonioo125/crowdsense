#!/usr/bin/env python
"""Evaluate CrowdSense on annotated video: the MOT20 training sequences with their MOTChallenge ground truth.

    python -I scripts/evaluate_mot.py                                  # baseline detector at 640 800 960 1280 px
    python -I scripts/evaluate_mot.py --detector runs/detector/train800 --name train800 --sizes 800 960
    python -I scripts/evaluate_mot.py --settings configs/settings.yaml runs/eval/settings_before.yaml

1. The detector runs once on every frame at every input size. The boxes are cached in runs/eval/<name>/dets/ and
   reused; delete them after retraining the detector.
2. Detection: AP50, and precision/recall/F1 at the model card threshold. Scored for all annotated pedestrians, and
   for those at least half visible (the others ignored). Static people, reflections and crowd regions are always
   ignored. MOT20 boxes cover the whole body even when it is hidden, while the detector was trained on COCO boxes
   of the visible part, so the half-visible numbers are the fairer ones.
3. Counting: people per frame, from the raw detections and from the tracker, against all annotated people (static
   people included).
4. Tracking: CLEAR MOT (MOTA, identity switches) of our tracker, fed with the annotated boxes (the tracker alone)
   and with the detector.
5. Crowd levels: each sequence needs a camera. configs/cameras/<sequence>.yaml is used if it exists; otherwise the
   camera is estimated from the sequence's annotated people and saved there. Every frame gets a level from the
   annotated tracks (the reference) and from detector + tracker, for each settings file (the first at every input
   size, the others, given for comparison, at the default size). Agreement is reported as Macro-F1. With --labels (CSV: sequence,start_s,end_s,level, labelled by people), both are also scored against
   the labels.

Results: runs/eval/<name>/report.json, report.md, counts.csv and levels.csv.
"""
from __future__ import annotations

import argparse
import configparser
import csv
import itertools
import json
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crowdsense.evaluation import clear_mot, count_errors, macro_f1, match_detections, precision_recall  # noqa: E402
from crowdsense.geometry import CameraConfig, estimate_camera_from_people, load_camera, visible_floor_zone  # noqa: E402
from crowdsense.metrics import Level, Settings  # noqa: E402
from crowdsense.pipeline import CrowdSense  # noqa: E402

PEDESTRIAN = 1                      # MOTChallenge classes
PEOPLE = (1, 2, 7)                  # pedestrian, person on vehicle, static person: all count as people
IGNORED = (2, 7, 8, 12, 13)         # person on vehicle, static person, distractor, reflection, crowd region
LEVELS = [lvl.name for lvl in Level]


@dataclass
class Frame:
    ped_ids: np.ndarray       # pedestrians that count for detection and tracking (class 1, flag 1)
    ped_boxes: np.ndarray
    ped_vis: np.ndarray
    ignore: np.ndarray        # boxes where detections count neither way
    people_ids: np.ndarray    # everybody (pedestrians, static people, people on vehicles): counting and levels
    people_boxes: np.ndarray


class Sequence:
    def __init__(self, path: Path, max_frames: int = 0):
        ini = configparser.ConfigParser()
        ini.read(path / "seqinfo.ini")
        s = ini["Sequence"]
        self.name, self.path = s["name"], path
        self.fps, self.size = float(s["frameRate"]), (int(s["imWidth"]), int(s["imHeight"]))
        self.length = min(int(s["seqLength"]), max_frames or 10**9)
        self.images = [path / s["imDir"] / f"{i:06d}{s['imExt']}" for i in range(1, self.length + 1)]
        a = np.loadtxt(path / "gt" / "gt.txt", delimiter=",", ndmin=2)
        a = a[np.argsort(a[:, 0], kind="stable")]
        fr, ids, cls, flag, vis = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 7].astype(int), a[:, 6], a[:, 8]
        box = np.c_[a[:, 2] - 1, a[:, 3] - 1, a[:, 2] - 1 + a[:, 4], a[:, 3] - 1 + a[:, 5]]  # 1-based -> 0-based
        ped, people, ign = (cls == PEDESTRIAN) & (flag == 1), np.isin(cls, PEOPLE), np.isin(cls, IGNORED)
        cut = np.searchsorted(fr, np.arange(1, self.length + 2))
        self.frames = []
        for k in range(self.length):
            sl = slice(cut[k], cut[k + 1])
            p, q, g = ped[sl], people[sl], ign[sl]
            self.frames.append(Frame(ids[sl][p], box[sl][p], vis[sl][p], box[sl][g], ids[sl][q], box[sl][q]))


def read_images(paths, workers: int = 4, ahead: int = 12):
    """Frames in order, decoded in background threads, at most ``ahead`` in memory."""
    import cv2

    with ThreadPoolExecutor(workers) as pool:
        it = iter(paths)
        queue = deque(pool.submit(cv2.imread, str(p)) for p in itertools.islice(it, ahead))
        while queue:
            img = queue.popleft().result()
            if img is None:
                raise RuntimeError("cannot read a frame")
            queue.extend(pool.submit(cv2.imread, str(p)) for p in itertools.islice(it, 1))
            yield img


def cache_path(out: Path, seq: Sequence, size: int) -> Path:
    return out / "dets" / f"{seq.name}_{size}.npz"


def run_detector(seqs, args, out: Path) -> None:
    jobs = [(seq, [s for s in args.sizes if not cache_path(out, seq, s).exists()]) for seq in seqs]
    jobs = [(seq, sizes) for seq, sizes in jobs if sizes]
    if not jobs:
        return
    from crowdsense.detector import TorchScriptDetector

    # one model per size: a TorchScript module specialises on the shapes it sees
    dets = {s: TorchScriptDetector(args.detector, args.device, size=s, min_score=args.min_score)
            for s in sorted({s for _, sizes in jobs for s in sizes})}
    for seq, sizes in jobs:
        acc = {s: ([], [], []) for s in sizes}
        ms = {s: [] for s in sizes}
        t0 = time.time()
        for i, img in enumerate(read_images(seq.images), 1):
            for s in sizes:
                t = time.perf_counter()
                b, sc = dets[s](img)
                ms[s].append(time.perf_counter() - t)
                acc[s][0].append(np.full(len(b), i, np.int32))
                acc[s][1].append(b.astype(np.float32).reshape(-1, 4))
                acc[s][2].append(sc.astype(np.float32))
            if i % 250 == 0 or i == seq.length:
                print(f"  detector on {seq.name}: {i}/{seq.length} frames, {time.time() - t0:.0f} s", flush=True)
        for s in sizes:
            path = cache_path(out, seq, s)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, frame=np.concatenate(acc[s][0]), boxes=np.concatenate(acc[s][1]),
                                scores=np.concatenate(acc[s][2]), threshold=dets[s].threshold,
                                ms=1000 * float(np.median(ms[s])), frames=seq.length)


def load_detections(out: Path, seq: Sequence, size: int):
    z = np.load(cache_path(out, seq, size))
    if int(z["frames"]) < seq.length:
        raise SystemExit(f"{cache_path(out, seq, size)} has {int(z['frames'])} frames, {seq.length} needed: delete it")
    f, b, s = z["frame"], z["boxes"], z["scores"]
    cut = np.searchsorted(f, np.arange(1, seq.length + 2))
    return [(b[cut[k]:cut[k + 1]], s[cut[k]:cut[k + 1]]) for k in range(seq.length)], float(z["threshold"]), float(z["ms"])


# ---------------------------------------------------------------------------------------------------------------------
# Detection and counting


def summarise_pr(pr: dict, thr: float) -> dict:
    k = int((pr["scores"] >= thr).sum())
    p, r = (float(pr["precision"][k - 1]), float(pr["recall"][k - 1])) if k else (0.0, 0.0)
    f1 = 2 * pr["precision"] * pr["recall"] / np.maximum(pr["precision"] + pr["recall"], 1e-9)
    best = int(np.argmax(f1)) if len(f1) else 0
    return {"AP50": round(pr["AP"], 4), "precision": round(p, 4), "recall": round(r, 4),
            "F1": round(2 * p * r / max(p + r, 1e-9), 4), "max_recall": round(float(pr["recall"][-1]), 4) if k else 0.0,
            "best_F1": round(float(f1[best]), 4) if len(f1) else 0.0,
            "best_F1_threshold": round(float(pr["scores"][best]), 3) if len(f1) else None, "n_gt": pr["n_gt"]}


def pr_curve_points(pr: dict, n: int = 60) -> dict:
    """A light copy of the precision/recall curve for plotting."""
    if not len(pr["recall"]):
        return {"recall": [], "precision": [], "score": []}
    idx = np.unique(np.linspace(0, len(pr["recall"]) - 1, n).round().astype(int))
    return {k: np.round(pr[v][idx], 4).tolist() for k, v in (("recall", "recall"), ("precision", "precision"),
                                                              ("score", "scores"))}


def detection_report(seqs, dets, thr: float) -> dict:
    """AP and thresholded scores per sequence and pooled, for all pedestrians and for the half-visible ones."""
    res = {}
    for subset in ("all", "visible"):
        pooled = [[], [], 0]
        rows = {}
        for seq in seqs:
            frames = []
            for g, (b, s) in zip(seq.frames, dets[seq.name]):
                if subset == "all":
                    frames.append((b, s, g.ped_boxes, g.ignore))
                else:
                    vis = g.ped_vis >= 0.5
                    frames.append((b, s, g.ped_boxes[vis], np.r_[g.ignore, g.ped_boxes[~vis]].reshape(-1, 4)))
            sc, hit, n_gt = match_detections(frames)
            pr = precision_recall(sc, hit, n_gt)
            rows[seq.name] = summarise_pr(pr, thr)
            pooled[0].append(sc), pooled[1].append(hit)
            pooled[2] += n_gt
        pr = precision_recall(np.concatenate(pooled[0]), np.concatenate(pooled[1]), pooled[2])
        rows["total"] = summarise_pr(pr, thr)
        rows["total"]["curve"] = pr_curve_points(pr)
        res[subset] = rows
    return res


def true_detection_scores(seqs, dets, thr: float, step: int = 5) -> dict:
    """Scores of the correct detections (matched one-to-one to a pedestrian at IoU >= 0.5, at any score), every
    ``step``-th frame: how many of them pass the threshold. Scores shift with the input size."""
    from scipy.optimize import linear_sum_assignment

    from crowdsense.tracker import iou_matrix

    scores = []
    for seq in seqs:
        for g, (b, s) in list(zip(seq.frames, dets[seq.name]))[::step]:
            if len(b) and len(g.ped_boxes):
                iou = iou_matrix(g.ped_boxes, b)
                r, c = linear_sum_assignment(-iou)
                scores.append(s[c[iou[r, c] >= 0.5]])
    sc = np.concatenate(scores) if scores else np.zeros(0)
    return {"n": int(len(sc)), "median": round(float(np.median(sc)), 4) if len(sc) else None,
            "above_threshold": round(float(np.mean(sc >= thr)), 4) if len(sc) else None}


def people_found(gt: np.ndarray, det: np.ndarray) -> int:
    """People matched one-to-one at IoU >= 0.5, plus those found only by a box of their visible part."""
    from scipy.optimize import linear_sum_assignment

    from crowdsense.tracker import iou_matrix

    if not len(gt) or not len(det):
        return 0
    iou = iou_matrix(gt, det)
    r, c = linear_sum_assignment(-iou)
    good = iou[r, c] >= 0.5
    hit = np.zeros(len(gt), bool)
    hit[r[good]] = True
    free = np.ones(len(det), bool)
    free[c[good]] = False
    rest = np.flatnonzero(~hit)
    part = visible_part_matches(gt[rest], det[free]).sum() if len(rest) and free.any() else 0
    return int(good.sum() + part)


def second_box_check(seqs, dets, thr: float, step: int = 5) -> dict:
    """What removing second boxes (tracker.remove_nested) does to the detections above the threshold: how many it
    removes, and how many fewer annotated people are found (every ``step``-th frame, all annotated people)."""
    from crowdsense.tracker import remove_nested

    removed = lost = boxes = people = 0
    for seq in seqs:
        for g, (b, s) in list(zip(seq.frames, dets[seq.name]))[::step]:
            m = s >= 0.1
            b, s = b[m], s[m]
            keep = remove_nested(b, s)
            above = s >= thr
            before, after = b[above], b[keep & above]
            removed += len(before) - len(after)
            boxes += len(before)
            people += len(g.people_boxes)
            lost += people_found(g.people_boxes, before) - people_found(g.people_boxes, after)
    return {"boxes": boxes, "removed": removed, "people": people, "people_lost": lost,
            "share_second_boxes": round(1 - lost / max(removed, 1), 4)}


def visible_part_matches(gt: np.ndarray, det: np.ndarray) -> np.ndarray:
    """For each person, whether a detection (not already matched at IoU >= 0.5) boxes only their visible upper part:
    it lies inside their box (80% of its area), starts at their head (within 15% of their height), is about as wide
    and at least a quarter as tall. One detection per person (Hungarian, closest top first)."""
    from scipy.optimize import linear_sum_assignment

    ix = np.clip(np.minimum(gt[:, None, 2], det[None, :, 2]) - np.maximum(gt[:, None, 0], det[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(gt[:, None, 3], det[None, :, 3]) - np.maximum(gt[:, None, 1], det[None, :, 1]), 0, None)
    det_area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
    gh, gw = gt[:, 3] - gt[:, 1], gt[:, 2] - gt[:, 0]
    top = np.abs(det[None, :, 1] - gt[:, None, 1]) / gh[:, None]
    ok = ((ix * iy / np.maximum(det_area[None], 1e-9) >= 0.8) & (top <= 0.15)
          & (np.abs((det[:, 2] - det[:, 0])[None] - gw[:, None]) <= 0.5 * gw[:, None])
          & ((det[:, 3] - det[:, 1])[None] >= 0.25 * gh[:, None]))
    hit = np.zeros(len(gt), bool)
    if ok.any():
        cost = np.where(ok, top, 10.0)
        r, c = linear_sum_assignment(cost)
        hit[r[cost[r, c] < 10]] = True
    return hit


def recall_by_visibility(seqs, dets, thr: float) -> dict:
    """Share of the pedestrians found per visibility band: matched one-to-one at IoU >= 0.5 with a detection above
    the threshold ("iou"), and, of the rest, found by a box of their visible upper part only ("visible_part"), which
    the full-body MOT20 boxes do not credit."""
    from scipy.optimize import linear_sum_assignment

    from crowdsense.tracker import iou_matrix

    bands = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]
    iou_hit, part_hit, total = np.zeros(len(bands)), np.zeros(len(bands)), np.zeros(len(bands))
    for seq in seqs:
        for g, (b, s) in zip(seq.frames, dets[seq.name]):
            b, gt = b[s >= thr], g.ped_boxes
            hit, part = np.zeros(len(gt), bool), np.zeros(len(gt), bool)
            if len(b) and len(gt):
                iou = iou_matrix(gt, b)
                r, c = linear_sum_assignment(-iou)
                good = iou[r, c] >= 0.5
                hit[r[good]] = True
                free = np.ones(len(b), bool)
                free[c[good]] = False
                rest = np.flatnonzero(~hit)
                if len(rest) and free.any():
                    part[rest] = visible_part_matches(gt[rest], b[free])
            for k, (lo, hi) in enumerate(bands):
                m = (g.ped_vis >= lo) & (g.ped_vis < hi)
                iou_hit[k] += hit[m].sum()
                part_hit[k] += part[m].sum()
                total[k] += m.sum()
    names = [f"{lo:.2f}-{min(hi, 1):.2f}" for lo, hi in bands]
    return {"bands": names, "people": [int(t) for t in total],
            "iou": [round(float(a / max(t, 1)), 4) for a, t in zip(iou_hit, total)],
            "visible_part": [round(float(a / max(t, 1)), 4) for a, t in zip(part_hit, total)]}


# ---------------------------------------------------------------------------------------------------------------------
# Cameras, tracking and levels


def camera_for(seq: Sequence, cameras_dir: Path) -> tuple[CameraConfig, str]:
    path = cameras_dir / f"{seq.name.lower()}.yaml"
    if path.exists():
        return load_camera(path), f"from {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}"
    step = max(1, round(seq.fps))                       # about one frame per second, the whole sequence
    boxes = np.concatenate([g.ped_boxes for g in seq.frames[::step]])
    cam, err, n = estimate_camera_from_people(boxes, seq.size)
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    feet = feet[feet[:, 1] > cam.horizon_v + 0.06 * seq.size[1]]
    zone = visible_floor_zone(cam, cam.homography().to_world(feet))
    config = CameraConfig(seq.name.lower(), cam.homography(), [zone], seq.fps, seq.size, model=cam)
    config.save(path)
    note = (f"# {seq.name} (MOT20 train, {seq.size[0]}x{seq.size[1]} frames). NOT MEASURED: camera height and tilt\n"
            f"# estimated from {n} annotated standing people (scripts/evaluate_mot.py), assuming they are 1.70 m tall\n"
            f"# and a {cam.hfov_deg:g} deg horizontal field of view; median head error {err:.0%} of the person height.\n"
            f"# The zone is the floor where distances can be measured (see geometry.visible_floor_zone). For the\n"
            f"# half-size preview videos the pipeline rescales this camera automatically.\n")
    path.write_text(note + path.read_text())
    return config, (f"estimated from {n} annotated people: {cam.height_m:.1f} m high, "
                    f"{np.degrees(cam.tilt_rad):.1f} deg down, head error {err:.0%}; zone {zone.area_m2:.0f} m2")


def compare_cameras(ref, cam, seq: Sequence, zone) -> dict:
    """How far floor measurements of ``cam`` are from those of the reference camera ``ref``: distances between
    annotated people closer than 3 m to each other (about one frame per second) and the area of the zone."""
    margin = 0.06 * seq.size[1]
    errs, far = [], []
    for g in seq.frames[::max(1, round(seq.fps))]:
        feet = np.c_[(g.ped_boxes[:, 0] + g.ped_boxes[:, 2]) / 2, g.ped_boxes[:, 3]]
        feet = feet[feet[:, 1] > max(ref.horizon_v, cam.horizon_v) + margin]
        if len(feet) < 2:
            continue
        a, b = ref.homography().to_world(feet), cam.homography().to_world(feet)
        da = np.linalg.norm(a[:, None] - a[None], axis=2)
        db = np.linalg.norm(b[:, None] - b[None], axis=2)
        i, j = np.triu_indices(len(feet), 1)
        close = (da[i, j] < 3.0) & (da[i, j] > 0.2)
        errs.append(db[i, j][close] / da[i, j][close] - 1)
        far.append(np.maximum(a[i, 1], a[j, 1])[close])          # depth of the pair (reference metres)
    e, d = np.concatenate(errs), np.concatenate(far)
    half = d >= np.median(d)
    poly_img = ref.homography().to_image(zone.polygon)
    poly_img[:, 1] = np.maximum(poly_img[:, 1], max(ref.horizon_v, cam.horizon_v) + margin)
    from crowdsense.geometry import polygon_area

    area_ratio = polygon_area(cam.homography().to_world(poly_img)) / polygon_area(ref.homography().to_world(poly_img))
    return {"pairs": int(len(e)), "distance_error_median": round(float(np.median(np.abs(e))), 4),
            "distance_bias": round(float(np.median(e)), 4),
            "distance_error_near_half": round(float(np.median(np.abs(e[~half]))), 4),
            "distance_error_far_half": round(float(np.median(np.abs(e[half]))), 4),
            "zone_area_error": round(float(area_ratio - 1), 4)}


def calibration_report(seq: Sequence, camera: CameraConfig, dets, thr: float) -> dict:
    """The camera estimated from detector boxes (as the live demo does), plain least squares vs the occlusion-robust
    fit, against the camera from the annotated people."""
    ref = camera.model
    if ref is None:
        return {"note": "the camera has no model to compare with"}
    out = {"reference": {"height_m": round(ref.height_m, 3), "tilt_deg": round(float(np.degrees(ref.tilt_rad)), 2)}}
    samples = {"first 8 s": range(0, min(seq.length, int(8 * seq.fps)), max(1, round(seq.fps / 5))),
               "whole video": range(0, seq.length, max(1, round(seq.fps)))}
    for label, frames in samples.items():
        boxes = np.concatenate([dets[k][0][dets[k][1] >= thr] for k in frames])
        out[label] = {}
        for name, occluded in (("plain", 0.0), ("robust", 0.10)):
            try:
                cam, err, n = estimate_camera_from_people(boxes, seq.size, occluded=occluded)
            except ValueError as e:
                out[label][name] = {"error": str(e)}
                continue
            out[label][name] = {"height_m": round(cam.height_m, 3), "tilt_deg": round(float(np.degrees(cam.tilt_rad)), 2),
                                "head_error": round(err, 4), "people": n,
                                **compare_cameras(ref, cam, seq, camera.zones[0])}
    return out


def zone_row(res) -> dict:
    (name, m), = res.zones.items()
    return {"level": m.level.name, "drivers": " ".join(m.drivers), "count": m.count, "density": m.density,
            "local_density": m.local_density, "proximity": m.proximity, "occupancy": m.occupancy}


def run_levels(seq, camera, settings, dets=None, thr=0.35, min_score=0.1):
    """Per-frame zone metrics from the annotated tracks (``dets`` None) or from detector + tracker. Also returns the
    tracker output for CLEAR MOT."""
    pipe = CrowdSense(camera, settings, seq.fps, thr, min_score)
    rows, tracks = [], []
    for k, g in enumerate(seq.frames):
        t = k / seq.fps
        if dets is None:
            res = pipe.measure(t, g.people_ids, g.people_boxes)
        else:
            b, s = dets[k]
            res = pipe.step(t, b, s)
            tracks.append((np.array([p.track_id for p in res.people], int),
                           np.array([p.box for p in res.people], float).reshape(-1, 4)))
        rows.append(zone_row(res))
    return rows, tracks


def tracker_on_ground_truth(seq: Sequence) -> dict:
    """Our tracker fed with the annotated pedestrian boxes: what remains is the tracker's own error."""
    from crowdsense.tracker import Tracker

    tr = Tracker(fps=seq.fps, high=0.5, low=0.1, new=0.6)
    frames = []
    for g in seq.frames:
        ids, boxes = tr.update(g.ped_boxes, np.ones(len(g.ped_boxes)))
        frames.append((g.ped_ids, g.ped_boxes, ids, boxes, g.ignore))
    return clear_mot(frames)


def read_labels(path) -> dict:
    labels = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            labels.setdefault(row["sequence"], []).append((float(row["start_s"]), float(row["end_s"]),
                                                           row["level"].strip().upper()))
    return labels


def label_of(spans, t: float):
    for a, b, lvl in spans:
        if a <= t < b:
            return lvl
    return None


def level_agreement(ref: list[str], det: list[str]) -> dict:
    m = macro_f1(ref, det, labels=[lvl for lvl in LEVELS if lvl in set(ref)])
    return {"macro_f1": round(m["macro_f1"], 4), "accuracy": round(m["accuracy"], 4),
            "per_class": {k: round(v, 4) for k, v in m["per_class"].items()},
            "confusion": {"labels": m["labels"], "matrix": m["confusion"].tolist()}}


def shares(levels: list[str]) -> dict:
    c = Counter(levels)
    return {lvl: round(c[lvl] / max(len(levels), 1), 4) for lvl in LEVELS}


def metric_means(rows: list[dict]) -> dict:
    keys = ("count", "density", "local_density", "proximity", "occupancy")
    out = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
    out["drivers"] = dict(Counter(d for r in rows for d in r["drivers"].split()))
    return out


# ---------------------------------------------------------------------------------------------------------------------


def write_markdown(rep: dict, path: Path) -> None:
    L = [f"# CrowdSense on MOT20 train: detector `{rep['detector']}`", "",
         f"{rep['frames']} frames from {', '.join(rep['sequences'])}. Detections are kept from score "
         f"{rep['min_score']}; the threshold is the model card's ({rep['threshold']}). {rep['note']}", "",
         "## Detector by input size", "",
         "| size | ms/frame | AP50 all | AP50 half-visible | recall | precision | F1 | best F1 (thr) | people found "
         "(raw) | count MAE | tracker: people found | count MAE | MOTA | ID switches | correct detections: median "
         "score, share above threshold |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for size, r in rep["sizes"].items():
        v, a, c, ct, tr = (r["detection"]["visible"]["total"], r["detection"]["all"]["total"], r["count_raw"]["total"],
                           r["count_tracker"]["total"], r["tracking"]["total"])
        L.append(f"| {size} | {r['ms']:.1f} | {a['AP50']:.3f} | {v['AP50']:.3f} | {v['recall']:.3f} | "
                 f"{v['precision']:.3f} | {v['F1']:.3f} | {v['best_F1']:.3f} ({v['best_F1_threshold']}) | "
                 f"{c['mean_pred'] / c['mean_true']:.0%} | {c['MAE']:.1f} | {ct['mean_pred'] / ct['mean_true']:.0%} | "
                 f"{ct['MAE']:.1f} | {tr['MOTA']:.3f} | {tr['IDSW']} | " +
                 (f"{r['true_scores']['median']:.3f}, {r['true_scores']['above_threshold']:.0%} |"
                  if r.get("true_scores", {}).get("median") is not None else " |"))
    L += ["", "Precision, recall and F1 at the card threshold, for half-visible pedestrians. Counts are for all "
          "annotated people (static people included); MAE in people per frame.", "",
          "## Per sequence (default size)", "",
          "| sequence | people/frame | AP50 half-visible | recall | people found (raw) | tracker | MOTA | ID switches "
          "| tracker on annotated boxes: MOTA | ID switches |", "|---|---|---|---|---|---|---|---|---|---|"]
    r = rep["sizes"][str(rep["default_size"])]
    for name in rep["sequences"]:
        v, c, ct, tr, tg = (r["detection"]["visible"][name], r["count_raw"][name], r["count_tracker"][name],
                            r["tracking"][name], rep["tracker_on_ground_truth"][name])
        L.append(f"| {name} | {c['mean_true']:.0f} | {v['AP50']:.3f} | {v['recall']:.3f} | "
                 f"{c['mean_pred'] / c['mean_true']:.0%} | {ct['mean_pred'] / ct['mean_true']:.0%} | {tr['MOTA']:.3f} | "
                 f"{tr['IDSW']} | {tg['MOTA']:.3f} | {tg['IDSW']} |")
    if rep.get("calibration"):
        L += ["", "## Camera from detected people (default size) vs camera from annotated people", "",
              "| sequence | footage | fit | height | tilt | people | distance error (median) | near half | far half "
              "| zone area error |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, c in rep["calibration"].items():
            ref = c.get("reference", {})
            L.append(f"| {name} | reference | annotated | {ref.get('height_m', 0):.2f} m | {ref.get('tilt_deg', 0):.1f}° "
                     "| | | | | |")
            for label in ("first 8 s", "whole video"):
                for fit, x in c.get(label, {}).items():
                    if "error" in x:
                        L.append(f"| {name} | {label} | {fit} | {x['error']} | | | | | | |")
                        continue
                    L.append(f"| {name} | {label} | {fit} | {x['height_m']:.2f} m | {x['tilt_deg']:.1f}° | {x['people']} | "
                             f"{x['distance_error_median']:.1%} | {x['distance_error_near_half']:.1%} | "
                             f"{x['distance_error_far_half']:.1%} | {x['zone_area_error']:+.0%} |")
    rv = rep["recall_by_visibility"]
    L += ["", "## Pedestrians found at the default size, by visibility", "",
          "| visible | pedestrians | matched (IoU ≥ 0.5) | + box of the visible part only |", "|---|---|---|---|"]
    L += [f"| {b} | {n} | {a:.0%} | {p:.0%} |" for b, n, a, p in zip(rv["bands"], rv["people"], rv["iou"],
                                                                     rv["visible_part"])]
    L += ["", "## Cameras", ""]
    L += [f"- {k}: {v}" for k, v in rep["cameras"].items()]
    for variant, vr in rep["levels"].items():
        L += ["", f"## Crowd levels with `{variant}`", "",
              "| sequence | source | OK | BUSY | CROWDED | CRITICAL | count | density | local density | close | "
              "drivers | agreement with reference (Macro-F1 / accuracy) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, sr in vr.items():
            for src, x in sr.items():
                sh, mm = x["shares"], x["means"]
                agree = (f"{x['agreement']['macro_f1']:.2f} / {x['agreement']['accuracy']:.2f}"
                         if "agreement" in x else "")
                L.append(f"| {name} | {src} | " + " | ".join(f"{sh[lvl]:.0%}" for lvl in LEVELS) +
                         f" | {mm['count']:.0f} | {mm['density']:.2f} | {mm['local_density']:.2f} | "
                         f"{mm['proximity']:.0%} | {', '.join(f'{k} {v}' for k, v in mm['drivers'].items()) or '-'} | "
                         f"{agree} |")
    path.write_text("\n".join(L) + "\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mot", default=str(ROOT / "data/mot20/MOT20/train"), help="folder with the MOT20 sequences")
    p.add_argument("--seqs", nargs="+", default=["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"])
    p.add_argument("--detector", default=str(ROOT / "runs/detector/baseline"))
    p.add_argument("--name", default="", help="results folder name (default: the detector's folder name)")
    p.add_argument("--sizes", nargs="+", type=int, default=[640, 800, 960, 1280])
    p.add_argument("--default-size", type=int, default=0, help="size for the per-sequence tables (default: first)")
    p.add_argument("--min-score", type=float, default=0.05)
    p.add_argument("--settings", nargs="+", default=[str(ROOT / "configs/settings.yaml")])
    p.add_argument("--cameras", default=str(ROOT / "configs/cameras"), help="camera YAMLs (made when missing)")
    p.add_argument("--labels", help="CSV sequence,start_s,end_s,level with crowd levels labelled by people")
    p.add_argument("--max-frames", type=int, default=0, help="only the first frames of each sequence (testing)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    out = ROOT / "runs/eval" / (args.name or Path(args.detector).name)
    if args.max_frames:
        out = out.with_name(out.name + f"_first{args.max_frames}")
    out.mkdir(parents=True, exist_ok=True)
    cameras_dir = out / "cameras" if args.max_frames else Path(args.cameras)   # a few frames: do not touch configs/
    seqs = [Sequence(Path(args.mot) / s, args.max_frames) for s in args.seqs]
    print(f"{sum(s.length for s in seqs)} frames in {len(seqs)} sequences; results in {out}", flush=True)
    run_detector(seqs, args, out)

    default_size = args.default_size or args.sizes[0]
    card = json.loads((Path(args.detector) / "model_card.json").read_text())
    rep = {"detector": Path(args.detector).name, "sequences": [s.name for s in seqs],
           "frames": sum(s.length for s in seqs), "min_score": args.min_score,
           "threshold": float(card["score_threshold"]), "default_size": default_size, "sizes": {},
           "note": "Timings include resizing and copying, measured while another job may share the GPU.",
           "tracker_on_ground_truth": {}, "cameras": {}, "levels": {}}
    count_rows = {s.name: [{"frame": k + 1, "true": len(g.people_boxes)} for k, g in enumerate(s.frames)] for s in seqs}

    cameras = {}
    for seq in seqs:
        try:
            cameras[seq.name], rep["cameras"][seq.name] = camera_for(seq, cameras_dir)
        except ValueError as e:
            rep["cameras"][seq.name] = f"no camera: {e}"
        print(f"  camera {seq.name}: {rep['cameras'][seq.name]}", flush=True)

    variants = {}
    for k, path in enumerate(args.settings):
        name = Path(path).stem if Path(path).stem not in variants else f"{Path(path).stem}_{k}"
        variants[name] = Settings.load(path)
    rep["settings"] = {name: {"file": str(path), **v.raw} for (name, v), path in zip(variants.items(), args.settings)}
    level_rows = []
    references = {}
    for name, settings in variants.items():
        rep["levels"][name] = {}
        for seq in seqs:
            if seq.name not in cameras:
                continue
            rows, _ = run_levels(seq, cameras[seq.name], settings)
            references[(name, seq.name)] = rows
            rep["levels"][name][seq.name] = {"reference": {"shares": shares([r["level"] for r in rows]),
                                                           "means": metric_means(rows)}}
            level_rows += [{"settings": name, "sequence": seq.name, "frame": k + 1, "source": "reference", **r}
                           for k, r in enumerate(rows)]

    for seq in seqs:
        rep["tracker_on_ground_truth"][seq.name] = tracker_on_ground_truth(seq)
    labels = read_labels(args.labels) if args.labels else {}

    for size in args.sizes:
        dets, ms = {}, []
        for seq in seqs:
            dets[seq.name], thr, t_ms = load_detections(out, seq, size)
            ms.append(t_ms)
        t0 = time.time()
        r = {"ms": float(np.median(ms)), "detection": detection_report(seqs, dets, thr),
             "true_scores": true_detection_scores(seqs, dets, thr)}
        r["count_raw"], r["count_tracker"], r["tracking"] = {}, {}, {}
        all_true, all_raw, all_trk, mot_frames = [], [], [], []
        for vi, (name, settings) in enumerate(variants.items()):
            if vi and size != default_size:      # settings files after the first are compared at the default size
                continue
            for seq in seqs:
                if seq.name in cameras:
                    rows, tracks = run_levels(seq, cameras[seq.name], settings, dets[seq.name], thr)
                    ref = references[(name, seq.name)]
                    entry = {"shares": shares([x["level"] for x in rows]), "means": metric_means(rows),
                             "agreement": level_agreement([x["level"] for x in ref], [x["level"] for x in rows])}
                    if seq.name in labels:
                        lab = [label_of(labels[seq.name], k / seq.fps) for k in range(seq.length)]
                        idx = [k for k, x in enumerate(lab) if x]
                        if idx:
                            entry["vs_labels"] = level_agreement([lab[k] for k in idx], [rows[k]["level"] for k in idx])
                            rep["levels"][name][seq.name]["reference"]["vs_labels"] = level_agreement(
                                [lab[k] for k in idx], [ref[k]["level"] for k in idx])
                    rep["levels"][name][seq.name][f"detector {size}"] = entry
                    level_rows += [{"settings": name, "sequence": seq.name, "frame": k + 1, "source": f"detector {size}",
                                    **x} for k, x in enumerate(rows)]
                else:
                    from crowdsense.tracker import Tracker

                    tr = Tracker(fps=seq.fps, high=thr, low=0.1, new=thr + 0.1)
                    tracks = [tr.update(b, s) for b, s in dets[seq.name]]
                if vi:
                    continue
                true = [len(g.people_boxes) for g in seq.frames]
                raw = [int((s >= thr).sum()) for _, s in dets[seq.name]]
                trk = [len(ids) for ids, _ in tracks]
                r["count_raw"][seq.name], r["count_tracker"][seq.name] = count_errors(raw, true), count_errors(trk, true)
                frames = [(g.ped_ids, g.ped_boxes, ids, boxes, g.ignore) for g, (ids, boxes) in zip(seq.frames, tracks)]
                r["tracking"][seq.name] = clear_mot(frames)
                mot_frames += frames
                all_true += true
                all_raw += raw
                all_trk += trk
                for row, a, b in zip(count_rows[seq.name], raw, trk):
                    row[f"raw_{size}"], row[f"tracker_{size}"] = a, b
        r["count_raw"]["total"], r["count_tracker"]["total"] = count_errors(all_raw, all_true), count_errors(all_trk, all_true)
        r["tracking"]["total"] = clear_mot(mot_frames)
        if size == default_size:
            rep["recall_by_visibility"] = recall_by_visibility(seqs, dets, thr)
            rep["second_boxes"] = second_box_check(seqs, dets, thr)
            rep["calibration"] = {seq.name: calibration_report(seq, cameras[seq.name], dets[seq.name], thr)
                                  for seq in seqs if seq.name in cameras}
        rep["sizes"][str(size)] = r
        v = r["detection"]["visible"]["total"]
        print(f"  size {size}: AP50 {r['detection']['all']['total']['AP50']:.3f} (half-visible {v['AP50']:.3f}), "
              f"recall {v['recall']:.3f}, people found {r['count_raw']['total']['mean_pred'] / r['count_raw']['total']['mean_true']:.0%}"
              f", MOTA {r['tracking']['total']['MOTA']:.3f}, IDSW {r['tracking']['total']['IDSW']} "
              f"({time.time() - t0:.0f} s)", flush=True)

    with open(out / "counts.csv", "w", newline="") as f:
        fields = ["sequence", *count_rows[seqs[0].name][0].keys()]
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for name, rows in count_rows.items():
            w.writerows({"sequence": name, **row} for row in rows)
    with open(out / "levels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["settings", "sequence", "frame", "source", "level", "drivers", "count", "density",
                               "local_density", "proximity", "occupancy"])
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()} for row in level_rows)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    write_markdown(rep, out / "report.md")
    print(f"wrote {out / 'report.md'}")


if __name__ == "__main__":
    main()
