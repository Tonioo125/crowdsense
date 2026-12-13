"""Evaluation against annotated video (MOTChallenge): detection AP50, counting error, tracking (CLEAR MOT: MOTA and
identity switches) and agreement of crowd levels (Macro-F1)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from crowdsense.tracker import iou_matrix


def _ignored(boxes: np.ndarray, ignore: np.ndarray | None, thr: float) -> np.ndarray:
    """Mask of the boxes lying mostly inside an ignored annotation (static people, reflections, crowd regions):
    intersection over the box's own area >= ``thr``, as for the COCO crowd regions in notebook 02."""
    if ignore is None or not len(ignore) or not len(boxes):
        return np.zeros(len(boxes), bool)
    lt = np.maximum(boxes[:, None, :2], ignore[None, :, :2])
    rb = np.minimum(boxes[:, None, 2:], ignore[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    return (inter / np.maximum(area, 1e-9)[:, None]).max(1) >= thr


def match_detections(frames, iou_thr: float = 0.5):
    """Detections of a video matched to the annotated people. ``frames``: iterable of (det_boxes, det_scores,
    gt_boxes, ignore_boxes). Returns ``(scores, hits, n_gt)``, to be passed to ``precision_recall``; the matches of
    several videos can be concatenated.

    Detections are matched to the annotations greedily in order of score, per frame (as in PASCAL VOC and notebook
    02). A detection that matches no person but lies inside an ignored annotation counts neither way."""
    scores, hits, n_gt = [], [], 0
    for boxes, sc, gt, ign in frames:
        n_gt += len(gt)
        order = np.argsort(-sc, kind="stable")
        boxes, sc = boxes[order], sc[order]
        iou = iou_matrix(boxes, gt)
        skip = _ignored(boxes, ign, iou_thr)
        taken = np.zeros(len(gt), bool)
        for k in range(len(boxes)):
            hit = False
            if len(gt):
                cand = np.where(taken, -1.0, iou[k])
                j = int(np.argmax(cand))
                if cand[j] >= iou_thr:
                    taken[j] = hit = True
            if hit or not skip[k]:
                hits.append(hit)
                scores.append(sc[k])
    return np.asarray(scores, float), np.asarray(hits, bool), n_gt


def precision_recall(scores, hits, n_gt: int) -> dict:
    """Precision/recall curve (detections by decreasing score) and AP: the area under the interpolated curve."""
    scores, hits = np.asarray(scores, float), np.asarray(hits, bool)
    if not len(scores) or not n_gt:
        return {"AP": 0.0, "precision": np.zeros(0), "recall": np.zeros(0), "scores": np.zeros(0), "n_gt": n_gt}
    order = np.argsort(-scores, kind="stable")
    tp = hits[order].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall, precision = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    env = np.maximum.accumulate(precision[::-1])[::-1]            # precision envelope
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * env))
    return {"AP": ap, "precision": precision, "recall": recall, "scores": scores[order], "n_gt": n_gt}


def average_precision(frames, iou_thr: float = 0.5) -> dict:
    """AP at IoU ``iou_thr`` over a video, with its precision/recall curve (see ``match_detections``)."""
    return precision_recall(*match_detections(frames, iou_thr))


def clear_mot(frames, iou_thr: float = 0.5) -> dict:
    """CLEAR MOT (Bernardin & Stiefelhagen 2008). ``frames``: iterable of (gt_ids, gt_boxes, hyp_ids, hyp_boxes,
    ignore_boxes). Correspondences from the previous frame are kept while their IoU stays >= ``iou_thr``; the rest
    are matched by the Hungarian algorithm. An identity switch is a person matched to a different track than the
    last time. Unmatched tracks on ignored annotations are not false positives.
    MOTA = 1 - (misses + false positives + switches) / annotated people."""
    fn = fp = idsw = tp = n_gt = 0
    prev: dict[int, int] = {}     # gt id -> hyp id in the previous frame
    last: dict[int, int] = {}     # gt id -> hyp id the last time it was matched
    hyp_seen: set[int] = set()
    gt_tracks: dict[int, int] = {}
    for gt_ids, gt_boxes, hyp_ids, hyp_boxes, ign in frames:
        hyp_ids = np.asarray(hyp_ids)
        iou = iou_matrix(gt_boxes, hyp_boxes)
        pos = {int(h): k for k, h in enumerate(hyp_ids)}
        pairs = []
        for g, gid in enumerate(gt_ids):
            h = pos.get(prev.get(int(gid), -1))
            if h is not None and iou[g, h] >= iou_thr:
                pairs.append((g, h))
        used_g, used_h = {g for g, _ in pairs}, {h for _, h in pairs}
        rest_g = [g for g in range(len(gt_ids)) if g not in used_g]
        rest_h = [h for h in range(len(hyp_ids)) if h not in used_h]
        if rest_g and rest_h:
            sub = iou[np.ix_(rest_g, rest_h)]
            for a, b in zip(*linear_sum_assignment(-sub)):
                if sub[a, b] >= iou_thr:
                    pairs.append((rest_g[a], rest_h[b]))
        prev = {}
        for g, h in pairs:
            gid, hid = int(gt_ids[g]), int(hyp_ids[h])
            if gid in last and last[gid] != hid:
                idsw += 1
            last[gid] = prev[gid] = hid
        for gid in gt_ids:
            gt_tracks[int(gid)] = gt_tracks.get(int(gid), 0) + 1
        matched = {h for _, h in pairs}
        skip = _ignored(hyp_boxes, ign, iou_thr)
        hyp_seen.update(int(h) for h in hyp_ids)
        tp += len(pairs)
        fn += len(gt_ids) - len(pairs)
        fp += sum(1 for h in range(len(hyp_ids)) if h not in matched and not skip[h])
        n_gt += len(gt_ids)
    return {"MOTA": 1 - (fn + fp + idsw) / max(n_gt, 1), "IDSW": idsw, "FP": fp, "FN": fn, "TP": tp, "GT": n_gt,
            "recall": tp / max(n_gt, 1), "precision": tp / max(tp + fp, 1), "gt_tracks": len(gt_tracks),
            "hyp_tracks": len(hyp_seen)}


def count_errors(predicted, true) -> dict:
    """Per-frame people counts: mean absolute error, mean signed error (negative = too few) and relative error."""
    p, t = np.asarray(predicted, float), np.asarray(true, float)
    return {"MAE": float(np.abs(p - t).mean()), "bias": float((p - t).mean()),
            "rel_error": float(np.abs(p - t).sum() / max(t.sum(), 1)), "mean_true": float(t.mean()),
            "mean_pred": float(p.mean())}


def macro_f1(y_true, y_pred, labels=None) -> dict:
    """Macro-F1 over the classes present in ``y_true`` (or ``labels``), with the per-class F1 and the confusion
    matrix (rows = true, columns = predicted)."""
    y_true, y_pred = list(y_true), list(y_pred)
    labels = list(labels) if labels is not None else sorted(set(y_true))
    allc = sorted(set(labels) | set(y_true) | set(y_pred), key=lambda c: (str(type(c)), c))
    cm = np.zeros((len(allc), len(allc)), int)
    index = {c: k for k, c in enumerate(allc)}
    for a, b in zip(y_true, y_pred):
        cm[index[a], index[b]] += 1
    f1 = {}
    for c in labels:
        k = index[c]
        tp, fp, fn = cm[k, k], cm[:, k].sum() - cm[k, k], cm[k, :].sum() - cm[k, k]
        f1[c] = 2 * tp / max(2 * tp + fp + fn, 1)
    return {"macro_f1": float(np.mean(list(f1.values()))) if f1 else 0.0, "per_class": f1, "labels": allc,
            "confusion": cm, "accuracy": float(np.trace(cm) / max(cm.sum(), 1))}
