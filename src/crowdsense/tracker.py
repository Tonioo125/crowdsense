"""Multi-person tracker: Kalman filter + Hungarian matching on box overlap (IoU), with ByteTrack's two stages.

Written from scratch after Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box"
(ECCV 2022) and Wojke et al., "Deep SORT" (2017) for the Kalman filter. Per frame:

1. every track predicts its box with a constant-velocity Kalman filter on (centre x, centre y, aspect, height);
2. confident detections (score >= ``high``) are matched to the tracks by the Hungarian algorithm on 1 - IoU;
3. the remaining tracks are matched to the weak detections (``low`` <= score < ``high``): these are mostly people
   who are partly hidden, and they keep their tracks alive instead of starting false new ones;
4. a new track starts from an unmatched confident detection (score >= ``new``) and is reported once it was seen
   in ``min_hits`` frames; a track that is not matched for ``max_lost_s`` seconds is dropped.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

_STD_POS, _STD_VEL = 1 / 20, 1 / 160   # noise relative to the box height (Deep SORT / ByteTrack values)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in ``a`` (N, 4) with every box in ``b`` (M, 4), xyxy."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def remove_nested(boxes, scores, overlap: float = 0.8, top: float = 0.15, width: float = 0.5) -> np.ndarray:
    """Mask of the detections to keep after removing a person's second box.

    The detector has no non-maximum suppression, and a person half hidden in a crowd sometimes gets two peaks: one
    box of the whole body and one of the upper body. Two boxes are taken for the same person when the smaller one
    lies inside the larger (``overlap`` of its area), their tops are within ``top`` of the larger box's height (the
    same head) and their widths differ by at most ``width`` of the larger width; the weaker box is dropped, greedily
    from the strongest. A person standing behind another has their head elsewhere, so is kept. On MOT20 about 85% of
    the boxes this removes are second boxes on a person who already has one (scripts/evaluate_mot.py)."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    s = np.asarray(scores, float).reshape(-1)
    n = len(b)
    keep = np.ones(n, bool)
    if n < 2:
        return keep
    order = np.argsort(-s, kind="stable")
    b = b[order]
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    area = w * h
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    first_big = area[:, None] >= area[None, :]
    big_h = np.where(first_big, h[:, None], h[None, :])
    big_w = np.where(first_big, w[:, None], w[None, :])
    same = ((ix * iy >= overlap * np.minimum(area[:, None], area[None, :]))
            & (np.abs(b[:, None, 1] - b[None, :, 1]) <= top * big_h)
            & (np.abs(w[:, None] - w[None, :]) <= width * big_w))
    np.fill_diagonal(same, False)
    kept = np.ones(n, bool)                               # in score order
    for j in np.flatnonzero(same.any(0)):
        if j and same[:j, j][kept[:j]].any():
            kept[j] = False
    keep[order[~kept]] = False
    return keep


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    w, h = b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]
    return np.stack([b[..., 0] + w / 2, b[..., 1] + h / 2, w / np.maximum(h, 1e-6), h], axis=-1)


def xyah_to_xyxy(s: np.ndarray) -> np.ndarray:
    h = s[..., 3]
    w = s[..., 2] * h
    return np.stack([s[..., 0] - w / 2, s[..., 1] - h / 2, s[..., 0] + w / 2, s[..., 1] + h / 2], axis=-1)


class KalmanBoxFilter:
    """Constant-velocity Kalman filter on (cx, cy, a, h) and their velocities, one step per frame."""

    def __init__(self):
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.Hm = np.eye(4, 8)

    @staticmethod
    def initiate(z: np.ndarray):
        h = z[3]
        std = [2 * _STD_POS * h, 2 * _STD_POS * h, 1e-2, 2 * _STD_POS * h,
               10 * _STD_VEL * h, 10 * _STD_VEL * h, 1e-5, 10 * _STD_VEL * h]
        return np.r_[z, np.zeros(4)], np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray):
        """Predicts all tracks at once: mean (N, 8), cov (N, 8, 8)."""
        h = mean[:, 3]
        std = np.stack([_STD_POS * h, _STD_POS * h, np.full_like(h, 1e-2), _STD_POS * h,
                        _STD_VEL * h, _STD_VEL * h, np.full_like(h, 1e-5), _STD_VEL * h], axis=1)
        Q = np.zeros_like(cov)
        Q[:, np.arange(8), np.arange(8)] = std**2
        return mean @ self.F.T, self.F @ cov @ self.F.T + Q

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray):
        h = mean[3]
        R = np.diag(np.square([_STD_POS * h, _STD_POS * h, 1e-1, _STD_POS * h]))
        S = self.Hm @ cov @ self.Hm.T + R
        K = np.linalg.solve(S, self.Hm @ cov).T          # cov H^T S^-1 (S and cov are symmetric)
        mean = mean + K @ (z - self.Hm @ mean)
        return mean, cov - K @ S @ K.T


class Track:
    def __init__(self, track_id: int, mean, cov, score: float, frame: int, det: int):
        self.id, self.mean, self.cov, self.score = track_id, mean, cov, score
        self.hits, self.last_frame, self.start_frame, self.det, self.confirmed = 1, frame, frame, det, False

    @property
    def box(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean[:4])


class Tracker:
    """``update(boxes, scores) -> (track_ids, boxes)`` once per frame (the interface agreed in docs/TASKS.md).

    Returns the confirmed tracks seen in this frame and their Kalman-smoothed boxes (xyxy pixels). ``det_index``
    then holds, for each of them, the index of its detection in the input."""

    def __init__(self, fps: float = 25.0, high: float = 0.35, low: float = 0.1, new: float = 0.45,
                 match_iou: float = 0.2, low_match_iou: float = 0.5, max_lost_s: float = 1.0, min_hits: int = 2):
        self.high, self.low, self.new, self.min_hits = high, low, new, min_hits
        self.match_iou, self.low_match_iou = match_iou, low_match_iou
        self.max_lost = max(1, round(max_lost_s * fps))
        self.kf = KalmanBoxFilter()
        self.reset()

    def reset(self) -> None:
        self.tracks: list[Track] = []
        self.frame, self.next_id, self.det_index = 0, 1, np.zeros(0, int)

    @staticmethod
    def _match(tracks, boxes, idx, min_iou):
        # Hungarian matching of tracks to the detections idx; pairs below min_iou stay unmatched.
        if not tracks or not len(idx):
            return [], list(range(len(tracks))), list(idx)
        iou = iou_matrix(np.array([t.box for t in tracks]), boxes[idx])
        rows, cols = linear_sum_assignment(1 - iou)
        pairs = [(r, int(idx[c])) for r, c in zip(rows, cols) if iou[r, c] >= min_iou]
        used_t, used_d = {r for r, _ in pairs}, {d for _, d in pairs}
        return pairs, [r for r in range(len(tracks)) if r not in used_t], [int(d) for d in idx if d not in used_d]

    def update(self, boxes, scores):
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float).reshape(-1)
        self.frame += 1
        if self.tracks:   # 1. predict every track
            mean, cov = self.kf.predict(np.array([t.mean for t in self.tracks]), np.array([t.cov for t in self.tracks]))
            for t, m, c in zip(self.tracks, mean, cov):
                t.mean, t.cov = m, c
        high = np.flatnonzero(scores >= self.high)
        low = np.flatnonzero((scores >= self.low) & (scores < self.high))

        # 2. confident detections against all tracks
        matched, rest_t, rest_high = self._match(self.tracks, boxes, high, self.match_iou)
        # 3. weak detections against the confirmed tracks that are still unmatched
        conf = [r for r in rest_t if self.tracks[r].confirmed]
        pairs, _, _ = self._match([self.tracks[r] for r in conf], boxes, low, self.low_match_iou)
        matched += [(conf[r], d) for r, d in pairs]

        for r, d in matched:
            t = self.tracks[r]
            t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xyah(boxes[d]))
            t.score, t.hits, t.last_frame, t.det = scores[d], t.hits + 1, self.frame, d
            t.confirmed |= t.hits >= self.min_hits
        # 4. drop lost tracks (tentative ones at once), start new tracks from unmatched confident detections
        self.tracks = [t for t in self.tracks if t.last_frame == self.frame
                       or (t.confirmed and self.frame - t.last_frame <= self.max_lost)]
        for d in rest_high:
            if scores[d] >= self.new:
                m, c = self.kf.initiate(xyxy_to_xyah(boxes[d]))
                t = Track(self.next_id, m, c, scores[d], self.frame, d)
                t.confirmed = self.min_hits <= 1
                self.tracks.append(t)
                self.next_id += 1

        out = [t for t in self.tracks if t.confirmed and t.last_frame == self.frame]
        self.det_index = np.array([t.det for t in out], int)
        return np.array([t.id for t in out], int), np.array([t.box for t in out]).reshape(-1, 4)

    @property
    def n_lost(self) -> int:
        """Confirmed tracks not seen in this frame but still kept (people who may be hidden for a moment)."""
        return sum(t.confirmed and t.last_frame < self.frame for t in self.tracks)
