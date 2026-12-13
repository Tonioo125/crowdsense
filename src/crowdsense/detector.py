"""Person detectors for the pipeline. All have the interface agreed in docs/TASKS.md:

    detect(frame_bgr) -> (boxes, scores)    boxes (N, 4) xyxy in pixels, scores (N,) in [0, 1]

- ``TorchScriptDetector``: the detector trained from scratch in notebooks/02 (``detector.torchscript.pt`` with its
  ``model_card.json``). It returns weak detections too (down to ``min_score``) for the tracker's second stage;
  ``threshold`` is the score from which a detection counts as a person (best F1 on minival).
- ``GroundTruthDetector``: the annotated boxes of a MOTChallenge sequence (``gt/gt.txt``) as perfect detections, to
  test the rest of the pipeline without detector errors.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def letterbox(frame_bgr: np.ndarray, size: int):
    """Resize so the long side is ``size`` and pad bottom/right with grey (114) to a square, RGB, as in training."""
    import cv2

    h, w = frame_bgr.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, s


class TorchScriptDetector:
    def __init__(self, run_dir, device: str = "cuda", size: int | None = None, min_score: float = 0.1):
        import torch

        run_dir = Path(run_dir)
        self.card = json.loads((run_dir / "model_card.json").read_text())
        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(str(run_dir / self.card["files"]["torchscript"]), map_location=self.device).eval()
        self.size = int(size or self.card["input"]["recommended_size"])
        if self.size % 32:
            raise ValueError(f"the input size must be a multiple of 32, got {self.size}")
        self.threshold = float(self.card["score_threshold"])
        self.min_score = min(min_score, self.threshold)
        self.name = run_dir.name
        self._torch = torch

    def __call__(self, frame_bgr: np.ndarray):
        img, s = letterbox(frame_bgr, self.size)
        with self._torch.inference_mode():
            boxes, scores = self.model(self._torch.from_numpy(img).permute(2, 0, 1)[None].to(self.device))
        scores = scores[0].float().cpu().numpy()
        keep = scores >= self.min_score
        b = boxes[0].float().cpu().numpy()[keep] / s
        h, w = frame_bgr.shape[:2]
        b[:, 0::2] = b[:, 0::2].clip(0, w)
        b[:, 1::2] = b[:, 1::2].clip(0, h)
        return b, scores[keep]

    detect = __call__


def read_mot_gt(path, min_visibility: float = 0.0) -> dict[int, np.ndarray]:
    """MOTChallenge ``gt.txt`` -> {frame: rows (id, x1, y1, x2, y2, visibility)} for pedestrians (class 1) that count
    for the evaluation (flag 1). Frames start at 1."""
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    a = a[(a[:, 6] == 1) & (a[:, 7] == 1) & (a[:, 8] >= min_visibility)]
    rows = np.c_[a[:, 1], a[:, 2], a[:, 3], a[:, 2] + a[:, 4], a[:, 3] + a[:, 5], a[:, 8]]
    frames = a[:, 0].astype(int)
    return {int(f): rows[frames == f] for f in np.unique(frames)}


class GroundTruthDetector:
    """Annotated boxes as detections (score 1). Frames are taken in order, so call it once per video frame;
    ``scale`` maps the annotation pixels to the video pixels (e.g. 0.5 for a half-size preview video)."""

    threshold, min_score, name = 0.5, 0.0, "ground truth"

    def __init__(self, gt_path, min_visibility: float = 0.0, scale: float = 1.0):
        self.gt, self.scale, self.frame = read_mot_gt(gt_path, min_visibility), scale, 0

    def __call__(self, frame_bgr=None):
        self.frame += 1
        rows = self.gt.get(self.frame, np.zeros((0, 6)))
        return rows[:, 1:5] * self.scale, np.ones(len(rows))

    detect = __call__
