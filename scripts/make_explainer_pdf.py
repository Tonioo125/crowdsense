#!/usr/bin/env python
"""Build docs/CrowdSense_explainer.pdf: how CrowdSense works, with diagrams and results.

    python scripts/make_explainer_pdf.py
    python scripts/make_explainer_pdf.py --detector runs/detector/train800 --eval runs/eval/train800

Reads the detector's model card and training log, the MOT20 evaluation of scripts/evaluate_mot.py (report.json,
counts.csv, levels.csv) and configs/settings.yaml. Writes the HTML next to the PDF and prints it with headless
Chrome or Edge (found automatically on Windows/WSL, Linux and macOS, or give --browser).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import explainer_diagrams as D  # noqa: E402

INK, INK2, AXIS, GRID = D.INK, D.INK2, D.AXIS, D.GRID
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STATUS = D.STATUS
LEVELS = ["OK", "BUSY", "CROWDED", "CRITICAL"]
# measured with notebooks/06_live_demo.ipynb on the same laptop (RTX 4070 Laptop GPU), 12 December 2026
LIVE = {"fps_realtime": 25.0, "skipped_realtime": 0, "fps_offline": 51.5, "pipeline_ms": 3.3}


# ---------------------------------------------------------------------------------------------------------------------
# Charts (matplotlib -> SVG with the text kept as text, so the PDF uses the document's font)


def plt_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.labelsize": 8.5,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "axes.titlesize": 9.5,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 8,
        "figure.dpi": 96, "savefig.transparent": True})
    return plt


def to_svg(fig) -> str:
    import matplotlib.pyplot as plt

    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    svg = buf.getvalue()
    svg = svg[svg.index("<svg"):]
    svg = re.sub(r"font-family:[^;\"']*", "font-family:'Segoe UI', system-ui, sans-serif", svg)
    svg = re.sub(r"font: (\d+(?:\.\d+)?)px '[^']*'", r"font: \1px 'Segoe UI', system-ui, sans-serif", svg)
    svg = re.sub(r'<svg ([^>]*?)width="[^"]*" height="[^"]*"', r'<svg \1style="width:100%;height:auto"', svg, count=1)
    return svg


def chart_training(metrics: list[dict]) -> str:
    plt = plt_setup()
    ep = np.array([int(r["epoch"]) for r in metrics])
    tl = np.array([float(r["train_loss"]) for r in metrics])
    val = [(int(r["epoch"]), float(r["val_loss"]), float(r["AP50"])) for r in metrics if r.get("AP50")]
    ve, vl, ap = (np.array(v) for v in zip(*val))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.28})
    a.plot(ep, tl, color=SERIES[0], label="training loss")
    a.plot(ve, vl, color=SERIES[1], marker="o", markersize=4, markeredgecolor="white", markeredgewidth=1,
           label="minival loss")
    a.set_title("Loss per epoch")
    a.set_xlabel("epoch")
    a.legend(loc="upper right")
    a.set_ylim(0, None)
    b.plot(ve, ap, color=SERIES[0], marker="o", markersize=4, markeredgecolor="white", markeredgewidth=1)
    k = int(np.argmax(ap))
    b.annotate(f"best {ap[k]:.3f} (epoch {ve[k]})", (ve[k], ap[k]), xytext=(-4, -30), textcoords="offset points",
               ha="right", fontsize=8, color=INK)
    b.set_title("AP50 on minival (every 5 epochs)")
    b.set_xlabel("epoch")
    b.set_ylim(min(0.4, ap.min() - 0.05), max(0.8, ap.max() + 0.03))
    return to_svg(fig)


def chart_by_size(rep: dict) -> str:
    plt = plt_setup()
    sizes = [int(s) for s in rep["sizes"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"wspace": 0.3})
    for k, name in enumerate(rep["sequences"]):
        ap = [rep["sizes"][str(s)]["detection"]["visible"][name]["AP50"] for s in sizes]
        found = [rep["sizes"][str(s)]["count_tracker"][name]["mean_pred"] / rep["sizes"][str(s)]["count_tracker"][name]["mean_true"]
                 for s in sizes]
        kw = dict(color=SERIES[k], marker="o", markersize=4, markeredgecolor="white", markeredgewidth=1, label=name)
        a.plot(sizes, ap, **kw)
        b.plot(sizes, np.array(found) * 100, **kw)
    a.set_title("AP50, half-visible people")
    b.set_title("People counted by the tracker, % of annotated")
    for ax in (a, b):
        ax.set_xticks(sizes)
        ax.set_xlabel("detector input size (px, long side)")
    a.set_ylim(0, 1)
    b.set_ylim(0, max(110, b.get_ylim()[1]))
    b.axhline(100, color=AXIS, linewidth=0.8)
    a.legend(loc="lower left", ncol=2)
    return to_svg(fig)


def chart_visibility(rep: dict) -> str:
    plt = plt_setup()
    rv = rep["recall_by_visibility"]
    if "bands" not in rv:                                    # older reports: IoU matches only
        rv = {"bands": list(rv), "iou": list(rv.values()), "visible_part": [0.0] * len(rv)}
    a, b = np.array(rv["iou"]) * 100, np.array(rv["visible_part"]) * 100
    x = np.arange(len(a))
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.bar(x, a, width=0.5, color=SERIES[0], label="matched (IoU ≥ 0.5)")
    ax.bar(x, np.maximum(b - 0.8, 0), bottom=a + 0.8, width=0.5, color=SERIES[1],   # 0.8-point gap between segments
           label="box of the visible part only")
    for xi, ai, bi in zip(x, a, b):
        ax.text(xi, ai + bi + 2, f"{ai + bi:.0f}%", ha="center", va="bottom", fontsize=8, color=INK)
    labels = []
    for band in rv["bands"]:
        lo, hi = (float(v) for v in band.split("-"))
        labels.append(f"{lo * 100:.0f}–{hi * 100:.0f}%")
    ax.set_xticks(x, labels)
    ax.set_xlabel("share of the person visible (annotation)")
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Pedestrians found, by visibility (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=7.5)
    return to_svg(fig)


def chart_counts(counts: list[dict], seq: str, size: int, fps: float) -> str:
    plt = plt_setup()
    rows = [r for r in counts if r["sequence"] == seq]
    t = np.array([int(r["frame"]) for r in rows]) / fps
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    series = [("annotated people", "true", SERIES[0]), (f"detections above threshold ({size} px)", f"raw_{size}", SERIES[1]),
              ("people tracked", f"tracker_{size}", SERIES[2])]
    for label, key, colour in series:
        ax.plot(t, [float(r[key]) for r in rows], color=colour, label=label, linewidth=1.4)
    ax.set_title(f"People per frame, {seq}")
    ax.set_xlabel("time (s)")
    ax.set_ylim(0, None)
    ax.legend(loc="lower right", ncol=3)
    return to_svg(fig)


def chart_calibration(rep: dict) -> str:
    plt = plt_setup()
    cal = rep["calibration"]
    names = [n for n in rep["sequences"] if n in cal and "whole video" in cal[n]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.3})
    x = np.arange(len(names))
    for ax, key, title in ((a, "distance_error_median", "Distance between nearby people: median error"),
                           (b, "zone_area_error", "Zone area error (density scales with it)")):
        for k, (fit, colour, label) in enumerate((("plain", SERIES[1], "plain fit"),
                                                 ("robust", SERIES[0], "with occlusion trimming"))):
            vals = [abs(cal[n]["whole video"][fit].get(key, np.nan)) * 100 for n in names]
            ax.bar(x + (k - 0.5) * 0.3, vals, width=0.27, color=colour, label=label)
            for xi, v in zip(x + (k - 0.5) * 0.3, vals):
                ax.text(xi, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(x, names)
        ax.set_title(title)
        ax.set_ylabel("%")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(ax.get_ylim()[1], 10) * 1.12)
    a.legend(loc="upper right")
    return to_svg(fig)


def level_strip_svg(rows_by_label: list[tuple[str, list[str]]], fps: float, width=680, row_h=13, gap=5, label_w=190) -> str:
    """Timeline of levels: one row per source, coloured by the status colour of the level of each frame."""
    n = max(len(r) for _, r in rows_by_label)
    h = len(rows_by_label) * (row_h + gap) + 22
    s = D.Svg(width, h, "lv" + str(abs(hash(tuple(lbl for lbl, _ in rows_by_label))) % 10**6))
    plot_w = width - label_w - 6
    for k, (label, levels) in enumerate(rows_by_label):
        y = k * (row_h + gap)
        s.text(label_w - 6, y + row_h - 3, label, 9.5, anchor="end", color=INK)
        start = 0
        for i in range(1, len(levels) + 1):
            if i == len(levels) or levels[i] != levels[start]:
                x0, x1 = label_w + start / n * plot_w, label_w + i / n * plot_w
                s.add(f'<rect x="{x0:.2f}" y="{y}" width="{max(x1 - x0, 0.3):.2f}" height="{row_h}" '
                      f'fill="{STATUS[levels[start]]}"/>')
                start = i
    secs = n / fps
    step = 10 if secs <= 60 else 20 if secs <= 120 else 30 if secs <= 150 else 60
    for t in np.arange(0, secs + 1e-9, step):
        x = label_w + t / secs * plot_w
        s.text(x, h - 6, f"{t:.0f} s", 8.5, color=INK2)
    return s.render()


def legend_levels() -> str:
    items = "".join(f'<span class="lv"><i style="background:{STATUS[lvl]}"></i>{lvl}</span>' for lvl in LEVELS)
    return f'<div class="legend">{items}</div>'


# ---------------------------------------------------------------------------------------------------------------------
# HTML helpers


def esc(s) -> str:
    return html.escape(str(s))


def table(head, rows, num_from=1, cls="") -> str:
    th = "".join(f'<th class="{"num" if k >= num_from else ""}">{h}</th>' for k, h in enumerate(head))
    body = "".join("<tr>" + "".join(f'<td class="{"num" if k >= num_from else ""}">{c}</td>' for k, c in enumerate(r))
                   + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def figure(content: str, caption: str, cls="") -> str:
    return f'<figure class="{cls}">{content}<figcaption>{caption}</figcaption></figure>'


def pct(x, digits=0) -> str:
    return f"{100 * x:.{digits}f}%"


def chip(level: str) -> str:
    ink = "#0b0b0b" if level == "BUSY" else "#ffffff"
    return f'<span class="chip" style="background:{STATUS[level]};color:{ink}">{level}</span>'


CSS = """
@page { size: A4; margin: 16mm 16mm 17mm 16mm;
  @bottom-left { content: "CrowdSense: how it works"; font: 7.5pt 'Segoe UI', sans-serif; color: #666666; }
  @bottom-right { content: counter(page) " / " counter(pages); font: 7.5pt 'Segoe UI', sans-serif; color: #666666; } }
@page :first { @bottom-left { content: none; } @bottom-right { content: none; } }
html { font-family: 'Segoe UI', system-ui, sans-serif; font-size: 9.4pt; line-height: 1.47; color: #191919; }
body { margin: 0; }
h1 { font-size: 17pt; font-weight: 600; margin: 8mm 0 3mm; letter-spacing: -0.2px; break-after: avoid; }
h1.page { break-before: page; margin-top: 0; }
h1.title { font-size: 27pt; margin: 18mm 0 2mm; break-before: avoid; letter-spacing: -0.5px; }
.subtitle { font-size: 12pt; color: #666666; margin: 0 0 8mm; max-width: 150mm; }
.meta { font-size: 8.8pt; color: #666666; margin-bottom: 6mm; }
h2 { font-size: 11.8pt; font-weight: 600; margin: 5mm 0 1.6mm; break-after: avoid; }
h3 { font-size: 10pt; font-weight: 600; margin: 3.5mm 0 1mm; break-after: avoid; }
p { margin: 0 0 2.2mm; } ul, ol { margin: 0 0 2.4mm; padding-left: 5mm; } li { margin: 0 0 0.8mm; }
figure { margin: 2.5mm 0 4mm; break-inside: avoid; }
figcaption { font-size: 8.3pt; color: #666666; margin-top: 1.2mm; line-height: 1.4; }
svg.diagram { display: block; height: auto; }
table { border-collapse: collapse; width: 100%; font-size: 8.5pt; margin: 1.5mm 0 3.5mm; break-inside: avoid;
  font-variant-numeric: tabular-nums; }
th { text-align: left; font-weight: 600; border-bottom: 1px solid #c2c2c2; padding: 1mm 1.6mm; vertical-align: bottom; }
td { border-bottom: 1px solid #e7e7e7; padding: 0.9mm 1.6mm; vertical-align: top; }
th.num, td.num { text-align: right; }
td.num { white-space: nowrap; }
table.compact td, table.compact th { padding: 0.6mm 1.4mm; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 3mm; margin: 4mm 0 6mm; }
.tile { border: 1px solid rgba(11,11,11,0.10); border-radius: 6px; padding: 3mm 3.2mm 2.6mm; }
.tile .v { font-size: 19pt; font-weight: 600; line-height: 1.15; }
.tile .l { font-size: 8.2pt; color: #666666; margin-top: 1mm; line-height: 1.35; }
.note { background: #f6f7f9; border-left: 3px solid #c2c2c2; padding: 2mm 3mm; margin: 2mm 0 3.5mm; break-inside: avoid; }
.note.good { border-left-color: #0aac23; } .note.warn { border-left-color: #fbb315; }
.chip { display: inline-block; padding: 0 1.4mm; border-radius: 3px; font-size: 7.8pt; font-weight: 600; line-height: 1.5; }
.legend { font-size: 8.3pt; color: #191919; margin: 1mm 0 0; }
.legend .lv { margin-right: 4mm; white-space: nowrap; }
.legend i { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 1.2mm; vertical-align: -1px; }
code { font-family: Consolas, 'Cascadia Mono', monospace; font-size: 8.3pt; background: #f2f3f5; padding: 0 0.8mm; border-radius: 2px;  white-space: nowrap; }
pre { font-family: Consolas, 'Cascadia Mono', monospace; font-size: 8pt; background: #f6f7f9; padding: 2.5mm 3mm;
  border-radius: 4px; white-space: pre-wrap; margin: 1mm 0 3mm; break-inside: avoid; line-height: 1.4; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 6mm; align-items: start; }
.toc { columns: 2; column-gap: 8mm; font-size: 9pt; margin: 0 0 4mm; padding-left: 5mm; }
.small { font-size: 8.4pt; color: #666666; }
.keep { break-inside: avoid; }
table.seq td:first-child { white-space: nowrap; }
table.terms td:first-child { width: 22%; } table.terms td:nth-child(2) { width: 34%; }
table.terms { break-inside: auto; } table.terms tr { break-inside: avoid; }
.strip { margin: 0 0 2.6mm; break-inside: avoid; }
.strip-title { font-size: 8.4pt; color: #191919; margin: 0 0 0.8mm; }
"""


# ---------------------------------------------------------------------------------------------------------------------


def load_inputs(args) -> dict:
    det = ROOT / args.detector
    ev = ROOT / args.eval
    card = json.loads((det / "model_card.json").read_text())
    config = json.loads((det / "config.json").read_text())
    with open(det / "metrics.csv", newline="") as f:
        metrics = list(csv.DictReader(f))
    meta = json.loads((ROOT / config["DATA_DIR"] / "meta.json").read_text())
    rep = json.loads((ev / "report.json").read_text())
    with open(ev / "counts.csv", newline="") as f:
        counts = list(csv.DictReader(f))
    levels = {}
    with open(ev / "levels.csv", newline="") as f:
        for r in csv.DictReader(f):
            levels.setdefault((r["settings"], r["sequence"], r["source"]), []).append(r["level"])
    sys.path.insert(0, str(ROOT / "src"))
    from crowdsense.metrics import Settings

    settings = Settings.load(ROOT / "configs/settings.yaml").raw      # the file merged with the code defaults
    # optional: INT8 compression (notebook 07) and the demo runs on stock footage (notebook 05)
    compression = []
    if (det / "compressed" / "compression_results.csv").exists():
        with open(det / "compressed" / "compression_results.csv", newline="") as f:
            compression = list(csv.DictReader(f))
    field = {}
    for folder in ("runs/demo_queue", "runs/demo_dense", "runs/demo_critical"):
        if (ROOT / folder / "demo_summary.csv").exists():
            with open(ROOT / folder / "demo_summary.csv", newline="") as f:
                field.update({r["clip"]: r for r in csv.DictReader(f)})
    return {"card": card, "config": config, "metrics": metrics, "meta": meta, "rep": rep, "counts": counts,
            "levels": levels, "settings": settings, "compression": compression, "field": field}


def find_browser(given: str | None) -> str:
    cands = [given] if given else [
        "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
        "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome") or "", shutil.which("chromium") or "", shutil.which("chromium-browser") or "",
        shutil.which("msedge") or ""]
    for c in cands:
        if c and Path(c).exists():
            return c
    raise SystemExit("no Chrome/Chromium/Edge found: give --browser")


def print_pdf(browser: str, html_path: Path, pdf_path: Path) -> None:
    windows = browser.startswith("/mnt/") or browser.lower().endswith(".exe")
    if windows and shutil.which("wslpath"):
        win = lambda p: subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True).stdout.strip()
        url = "file:///" + win(html_path).replace("\\", "/")
        out = win(pdf_path)
        profile = "C:\\Windows\\Temp\\crowdsense-pdf-profile"
    else:
        url, out, profile = html_path.resolve().as_uri(), str(pdf_path), str(Path("/tmp/crowdsense-pdf-profile"))
    cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
           f"--print-to-pdf={out}", url]
    subprocess.run(cmd, capture_output=True, timeout=180)
    if not pdf_path.exists():
        raise SystemExit("printing failed: " + " ".join(cmd))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--detector", default="runs/detector/baseline")
    p.add_argument("--eval", default="runs/eval/baseline")
    p.add_argument("--out", default="docs/CrowdSense_explainer.pdf")
    p.add_argument("--browser")
    p.add_argument("--html-only", action="store_true")
    args = p.parse_args(argv)
    from explainer_text import build_html   # the document text, kept apart from the machinery

    data = load_inputs(args)
    body = build_html(data, sys.modules[__name__])
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    html_path = out.with_suffix(".html")
    html_path.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>CrowdSense: how it works'
                         f'</title><style>{CSS}</style></head><body>{body}</body></html>')
    print(f"wrote {html_path}")
    if not args.html_only:
        if out.exists():
            out.unlink()
        print_pdf(find_browser(args.browser), html_path, out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
