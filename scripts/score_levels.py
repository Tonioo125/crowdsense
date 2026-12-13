#!/usr/bin/env python
"""Score the crowd levels of a CrowdSense log against levels labelled by people (Macro-F1 and confusion matrix).

    crowdsense-run --source hall.mp4 --camera configs/cameras/hall.yaml --log runs/pipeline/hall.csv
    python scripts/score_levels.py --log runs/pipeline/hall.csv --labels hall_labels.csv

Labels CSV: start_s,end_s,level[,zone] with level OK, BUSY, CROWDED or CRITICAL and times in seconds of video. Label
what a person watching the clip would call the scene, for example in 10 s steps; frames without a label are not
scored. Without a zone column the label applies to every zone of the log. Several logs and label files can be given
in pairs (--log a.csv b.csv --labels a_labels.csv b_labels.csv); the scores are then pooled.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crowdsense.evaluation import macro_f1  # noqa: E402

LEVELS = ["OK", "BUSY", "CROWDED", "CRITICAL"]


def read_labels(path) -> list[tuple[float, float, str, str | None]]:
    spans = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            level = row["level"].strip().upper()
            if level not in LEVELS:
                raise SystemExit(f"{path}: unknown level {row['level']!r} (use {', '.join(LEVELS)})")
            spans.append((float(row["start_s"]), float(row["end_s"]), level, (row.get("zone") or "").strip() or None))
    return spans


def pairs(log_path, label_path) -> tuple[list[str], list[str]]:
    spans = read_labels(label_path)
    truth, pred = [], []
    with open(log_path, newline="") as f:
        for row in csv.DictReader(f):
            t = float(row["t"])
            for a, b, level, zone in spans:
                if a <= t < b and (zone is None or zone == row["zone"]):
                    truth.append(level)
                    pred.append(row["level"])
                    break
    return truth, pred


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--log", nargs="+", required=True, help="CSV log(s) of crowdsense-run --log")
    p.add_argument("--labels", nargs="+", required=True, help="label CSV(s), one per log")
    args = p.parse_args(argv)
    if len(args.log) != len(args.labels):
        raise SystemExit("give one label file per log")
    truth, pred = [], []
    for log_path, label_path in zip(args.log, args.labels):
        a, b = pairs(log_path, label_path)
        print(f"{log_path}: {len(a)} labelled frames")
        truth += a
        pred += b
    if not truth:
        raise SystemExit("no labelled frames: check that the label times fall inside the video")
    labels = [lvl for lvl in LEVELS if lvl in set(truth) | set(pred)]
    m = macro_f1(truth, pred, labels=[lvl for lvl in LEVELS if lvl in set(truth)])
    print(f"\nMacro-F1 {m['macro_f1']:.3f} over the labelled levels, accuracy {m['accuracy']:.3f}")
    for lvl, f1 in m["per_class"].items():
        print(f"  F1 {lvl:<8} {f1:.3f}")
    full = macro_f1(truth, pred, labels=labels)
    order = [full["labels"].index(lvl) for lvl in labels]          # by severity, not alphabetically
    cm = full["confusion"][order][:, order]
    width = max(len(x) for x in labels) + 2
    print("\nframes; rows: labelled, columns: CrowdSense")
    print(" " * width + "".join(f"{x:>{width}}" for x in labels))
    for lvl, row in zip(labels, cm):
        print(f"{lvl:<{width}}" + "".join(f"{int(v):>{width}}" for v in row))


if __name__ == "__main__":
    main()
