"""SVG diagrams for the CrowdSense explainer PDF (scripts/make_explainer_pdf.py). Plain SVG strings, no dependencies.

Stage colours (identity, used the same way in every diagram): detector blue, tracker orange, floor aqua, motion
yellow, metrics violet; text always in the ink colours."""
from __future__ import annotations

import html

import numpy as np

INK, INK2, AXIS, GRID, WASH = "#191919", "#666666", "#c2c2c2", "#e7e7e7", "#f6f7f9"
STAGE = {"input": "#666666", "detector": "#257de0", "tracker": "#f47230", "floor": "#00b894", "motion": "#f2a600",
         "metrics": "#6a4ce2", "output": "#666666"}
STATUS = {"OK": "#0aac23", "BUSY": "#fbb315", "CROWDED": "#f18a59", "CRITICAL": "#dc3c3d"}


class Svg:
    def __init__(self, w: int, h: int, uid: str):
        self.w, self.h, self.uid, self.parts = w, h, uid, []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=12, anchor="middle", weight=400, color=INK, italic=False):
        style = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
                 f'fill="{color}"{style}>{html.escape(str(s))}</text>')

    def lines(self, x, y, rows, size=11, anchor="middle", gap=None, first_weight=600, color=INK2):
        gap = gap or size * 1.35
        for k, row in enumerate(rows):
            self.text(x, y + k * gap, row, size + (1 if k == 0 and first_weight > 400 else 0), anchor,
                      first_weight if k == 0 else 400, INK if k == 0 else color)

    def box(self, x, y, w, h, rows, accent=None, fill="#ffffff", size=11, rx=8, stroke=AXIS):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="1"/>')
        if accent:
            self.add(f'<path d="M{x + rx} {y} H{x + w - rx} A{rx} {rx} 0 0 1 {x + w} {y + rx} V{y + 4} H{x} V{y + rx} '
                     f'A{rx} {rx} 0 0 1 {x + rx} {y} Z" fill="{accent}"/>')
        n = len(rows)
        gap = size * 1.38
        y0 = y + h / 2 - (n - 1) * gap / 2 + size * 0.36 + (2 if accent else 0)
        self.lines(x + w / 2, y0, rows, size, gap=gap)

    def arrow(self, pts, label=None, color=INK2, width=1.4, label_at=0.5, label_dy=-6, label_anchor="middle",
              dashed=False):
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash} '
                 f'marker-end="url(#{self.uid}-arrow)" stroke-linejoin="round" stroke-linecap="round"/>')
        if label:
            (x1, y1), (x2, y2) = pts[0], pts[-1]
            if len(pts) > 2:
                (x1, y1), (x2, y2) = pts[len(pts) // 2 - 1], pts[len(pts) // 2]
            self.text(x1 + (x2 - x1) * label_at, y1 + (y2 - y1) * label_at + label_dy, label, 10, label_anchor,
                      color=INK2)

    def line(self, x1, y1, x2, y2, color=AXIS, width=1, dashed=False):
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                 f'stroke-width="{width}"{dash}/>')

    def render(self, max_width: str = "100%") -> str:
        defs = (f'<defs><marker id="{self.uid}-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{INK2}"/></marker>'
                f'</defs>')
        return (f'<svg class="diagram" viewBox="0 0 {self.w} {self.h}" style="width:{max_width}" '
                f'xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, system-ui, sans-serif">{defs}'
                + "".join(self.parts) + "</svg>")


def pipeline(det_ms: float, pipe_ms: float) -> str:
    s = Svg(680, 250, "pipe")
    w, h = 148, 84
    xs = [6, 178, 350, 524]
    top = [("input", ["Video frame", "camera, file or stream", "e.g. 1920×1080, 25 fps"]),
           ("detector", ["Detector", "own CNN, from scratch", f"→ boxes + scores ({det_ms:.1f} ms)"]),
           ("tracker", ["Tracker", "Kalman + Hungarian", "→ IDs, smoothed boxes"]),
           ("floor", ["Floor mapping", "homography / camera model", "→ positions in metres"])]
    bottom = [("motion", ["Speed & motion", "1 s regression + EMA", "→ standing, walking, running"]),
              ("metrics", ["Zone metrics", "density, local density,", "proximity, occupancy"]),
              ("metrics", ["Crowd level", "worst of the metrics,", "smoothed → 4 levels"]),
              ("output", ["Output", "overlay, live window,", "CSV log per frame"])]
    for x, (stage, rows) in zip(xs, top):
        s.box(x, 14, w, h, rows, STAGE[stage], size=10.5)
    for x, (stage, rows) in zip(xs[::-1], bottom):
        s.box(x, 152, w, h, rows, STAGE[stage], size=10.5)
    for k in range(3):
        s.arrow([(xs[k] + w + 3, 56), (xs[k + 1] - 4, 56)])
    s.arrow([(xs[3] + w / 2, 14 + h + 3), (xs[3] + w / 2, 152 - 4)])
    for a, b in zip(xs[::-1][:-1], xs[::-1][1:]):
        s.arrow([(a - 3, 194), (b + w + 4, 194)])
    s.text(262, 129, f"everything after the detector: {pipe_ms:.1f} ms per frame on the CPU", 10, color=INK2,
           italic=True)
    return s.render()


def detector_architecture() -> str:
    s = Svg(680, 380, "arch")
    bx, bw, fx, fw, hx, hw = 10, 196, 262, 168, 486, 186
    rows = [("Input image", "640 × 640 × 3 (uint8 RGB)"), ("Stem: 3×3 conv, stride 2", "320 × 320 × 24"),
            ("CSP stage 1 (1 res. block)", "160 × 160 × 48 · stride 4"),
            ("CSP stage 2 (2 res. blocks)", "80 × 80 × 96 · stride 8"),
            ("CSP stage 3 (3 res. blocks)", "40 × 40 × 192 · stride 16"),
            ("CSP stage 4 (1 block) + SPP", "20 × 20 × 288 · stride 32")]
    ys = [8, 66, 124, 182, 240, 298]
    for y, (a, b) in zip(ys, rows):
        s.box(bx, y, bw, 46, [a, b], STAGE["detector"] if y > 8 else STAGE["input"], size=10.5)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        s.arrow([(bx + bw / 2, y0 + 47), (bx + bw / 2, y1 - 3)])
    s.text(bx + bw / 2, 362, "backbone (CSP-ResNet)", 11, weight=600, color=INK2)
    fpn = [("P2", "160 × 160 × 48"), ("P3", "80 × 80 × 72"), ("P4", "40 × 40 × 96"), ("P5", "20 × 20 × 120")]
    for (name, shape), y in zip(fpn, ys[2:]):
        s.box(fx, y, fw, 46, [name, shape], fill=WASH, size=10.5)
        s.arrow([(bx + bw + 2, y + 23), (fx - 4, y + 23)], "1×1" if name == "P5" else None)
    for y_hi, y_lo in zip(ys[5:2:-1], ys[4:1:-1]):
        s.arrow([(fx + fw / 2, y_hi - 1), (fx + fw / 2, y_lo + 49)])
        s.text(fx + fw / 2 + 9, (y_hi + y_lo + 46) / 2 + 4, "×2 up, add, 3×3 conv", 9.5, anchor="start", color=INK2)
    s.text(fx + fw / 2, 362, "neck (FPN, top-down to stride 4)", 11, weight=600, color=INK2)
    s.box(hx, 90, hw, 58, ["Heatmap head", "3×3 conv + 1×1 → 160×160×1", "sigmoid: person-centre score"],
          STAGE["detector"], size=10.5)
    s.box(hx, 166, hw, 58, ["Box head", "3×3 conv + 1×1 → 160×160×4", "softplus × 16: l, t, r, b (px)"],
          STAGE["detector"], size=10.5)
    s.arrow([(fx + fw + 2, ys[2] + 23), (fx + fw + 22, ys[2] + 23), (fx + fw + 22, 119), (hx - 4, 119)])
    s.arrow([(fx + fw + 22, ys[2] + 23), (fx + fw + 22, 195), (hx - 4, 195)])
    s.box(hx, 250, hw, 76, ["Decoding (inside the model file)", "peaks: 3×3 max-pool, top 500",
                            "box = centre − (l, t) … + (r, b)", "no NMS; keep score ≥ 0.35"], fill=WASH, size=10.5)
    s.arrow([(hx + hw / 2, 225), (hx + hw / 2, 247)])
    s.text(hx + hw / 2, 362, "heads + decoding", 11, weight=600, color=INK2)
    return s.render()


def targets() -> str:
    s = Svg(680, 252, "tgt")
    cell, x0, y0, nx, ny = 11, 16, 14, 17, 19
    for i in range(nx + 1):
        s.line(x0 + i * cell, y0, x0 + i * cell, y0 + ny * cell, GRID)
    for j in range(ny + 1):
        s.line(x0, y0 + j * cell, x0 + nx * cell, y0 + j * cell, GRID)
    bx1, by1, bx2, by2 = x0 + 4 * cell, y0 + 2 * cell, x0 + 12.4 * cell, y0 + 17.6 * cell
    cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
    rx, ry = 0.54 * (bx2 - bx1) / 2, 0.54 * (by2 - by1) / 2
    s.add('<defs><radialGradient id="tgt-g"><stop offset="0" stop-color="#257de0" stop-opacity="0.9"/>'
          '<stop offset="0.55" stop-color="#257de0" stop-opacity="0.35"/><stop offset="1" stop-color="#257de0" '
          'stop-opacity="0.04"/></radialGradient></defs>')
    s.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="url(#tgt-g)"/>')
    s.add(f'<rect x="{bx1}" y="{by1}" width="{bx2 - bx1}" height="{by2 - by1}" fill="none" stroke="{INK}" '
          f'stroke-width="1.6"/>')
    ccx, ccy = x0 + (int((cx - x0) / cell) + 0.5) * cell, y0 + (int((cy - y0) / cell) + 0.5) * cell
    s.add(f'<rect x="{ccx - cell / 2}" y="{ccy - cell / 2}" width="{cell}" height="{cell}" fill="#0e3d7e"/>')
    for (tx, ty, lab, lx, ly) in [(bx1, ccy, "l", -9, -4), (bx2, ccy, "r", 9, -4), (ccx, by1, "t", 8, 16),
                                  (ccx, by2, "b", 8, -8)]:
        s.arrow([(ccx, ccy), (tx + (2 if tx == bx1 else -2 if tx == bx2 else 0),
                              ty + (2 if ty == by1 else -2 if ty == by2 else 0))], color=INK, width=1.2)
        s.text((ccx + tx) / 2 + lx, (ccy + ty) / 2 + ly, lab, 12, weight=600)
    s.text(x0 + nx * cell / 2, y0 + ny * cell + 16, "one cell = 4 × 4 input pixels", 10, color=INK2)
    tx = 232
    s.lines(tx, 30, ["Training target for one person (TTFNet style)",
                     "Heatmap: 1 at the cell of the box centre, falling off as an elliptical",
                     "Gaussian 0.54 × the box size (σ = window / 6). People overlap: max.",
                     "Boxes: every cell under the Gaussian learns the distances l, t, r, b",
                     "to the box sides; its weight is the Gaussian value × log(box area).",
                     "COCO crowd regions: no heatmap loss inside them (ignored)."], 11, anchor="start", gap=17)
    s.lines(tx, 150, ["Loss = focal loss (heatmap) + 5 × GIoU loss (boxes)",
                      "Focal loss (CenterNet): rare positives weighted up, easy negatives",
                      "and cells near a centre (Gaussian close to 1) weighted down.",
                      "GIoU: overlap of predicted and true box, also useful when they do not touch."],
            11, anchor="start", gap=17)
    return s.render()


def tracker_flow(high: float, low: float, new: float) -> str:
    s = Svg(680, 214, "trk")
    w, h, xs = 154, 122, [4, 179, 354, 526]
    steps = [("1  Predict", ["Kalman filter moves every", "track to this frame", "(constant velocity on", "centre, aspect, height)"]),
             ("2  Stage 1", [f"confident detections", f"(score ≥ {high:.2f}) ↔ all tracks:", "Hungarian matching", "on IoU, keep IoU ≥ 0.2"]),
             ("3  Stage 2", [f"weak detections ({low:.2f}–{high:.2f})", "↔ confirmed tracks still", "unmatched; keep IoU ≥ 0.5", "(occluded people)"]),
             ("4  Update", ["matched: Kalman update,", "confirmed after 2 hits;", f"new track if score ≥ {new:.2f};", "unmatched: kept 1 s"])]
    for x, (title, rows) in zip(xs, steps):
        s.box(x, 8, w, h, [title, *rows], STAGE["tracker"], size=10.5)
    for a, b in zip(xs[:-1], xs[1:]):
        s.arrow([(a + w + 3, 69), (b - 4, 69)])
    s.lines(4, 156, ["Output every frame: the confirmed tracks seen in this frame, with their IDs and Kalman-smoothed boxes.",
                     "Why two stages: a half-hidden person gets a weak score. A weak detection may continue an existing track",
                     "but never start one, so short occlusions do not break tracks and weak false alarms do not add people."],
            10.5, anchor="start", gap=17, first_weight=600, color=INK2)
    return s.render()


def camera_geometry() -> str:
    s = Svg(680, 262, "cam")
    floor = 214
    s.line(10, floor, 470, floor, INK, 1.4)
    for x in range(14, 470, 14):
        s.line(x, floor, x - 7, floor + 7, AXIS)
    cx, cy = 56, 62
    s.line(cx, cy + 8, cx, floor, INK2, 3)
    s.add(f'<rect x="{cx - 14}" y="{cy - 9}" width="28" height="18" rx="3" fill="{INK}"/>')
    s.line(cx + 14, cy, cx + 22, cy, INK, 4)
    tilt = np.radians(20)
    ox, oy = cx + 22, cy
    s.line(ox, oy, ox + 250 * np.cos(tilt), oy + 250 * np.sin(tilt), INK2, 1, dashed=True)
    s.line(ox, oy, ox + 130, oy, AXIS, 1, dashed=True)
    s.add(f'<path d="M{ox + 95} {oy} A95 95 0 0 1 {ox + 95 * np.cos(tilt):.1f} {oy + 95 * np.sin(tilt):.1f}" '
          f'fill="none" stroke="{INK}" stroke-width="1"/>')
    s.text(ox + 136, oy + 4, "θ (tilt)", 11, anchor="start")
    s.text(ox + 250 * np.cos(tilt) + 6, oy + 250 * np.sin(tilt) + 4, "optical axis", 9.5, anchor="start",
           color=INK2)
    s.add(f'<line x1="{cx - 26}" y1="{cy}" x2="{cx - 26}" y2="{floor}" stroke="{INK}" stroke-width="1" '
          f'marker-start="url(#cam-arrow)" marker-end="url(#cam-arrow)"/>')
    s.text(cx - 32, (cy + floor) / 2 + 4, "h", 13, anchor="end", weight=600)
    px, head = 400, floor - 112
    s.add(f'<rect x="{px - 9}" y="{head + 16}" width="18" height="{floor - head - 16}" rx="7" fill="#257de0" '
          f'fill-opacity="0.85"/>')
    s.add(f'<circle cx="{px}" cy="{head + 8}" r="8" fill="#257de0" fill-opacity="0.85"/>')
    s.line(ox, oy, px - 2, floor, "#00b894", 1.6)
    s.line(ox, oy, px - 2, head + 2, "#f47230", 1.6)
    s.text(300, 68, "ray to the head", 10, color=INK2)
    s.text(282, 196, "ray to the feet", 10, color=INK2)
    s.add(f'<line x1="{px + 24}" y1="{head}" x2="{px + 24}" y2="{floor}" stroke="{INK}" stroke-width="1" '
          f'marker-start="url(#cam-arrow)" marker-end="url(#cam-arrow)"/>')
    s.text(px + 30, (head + floor) / 2 + 4, "1.70 m", 11, anchor="start")
    s.add(f'<line x1="{cx}" y1="{floor + 20}" x2="{px}" y2="{floor + 20}" stroke="{INK}" stroke-width="1" '
          f'marker-start="url(#cam-arrow)" marker-end="url(#cam-arrow)"/>')
    s.text((cx + px) / 2, floor + 38, "distance along the floor", 10, color=INK2)
    ix, iy, iw, ih = 498, 30, 176, 120
    s.add(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" fill="{WASH}" stroke="{AXIS}"/>')
    s.line(ix, iy + 24, ix + iw, iy + 24, INK2, 1, dashed=True)
    s.text(ix + iw - 4, iy + 18, "horizon", 9, anchor="end", color=INK2)
    s.add(f'<rect x="{ix + 70}" y="{iy + 44}" width="22" height="58" fill="none" stroke="#257de0" stroke-width="1.6"/>')
    s.line(ix + 92, iy + 44, ix + 118, iy + 44, "#f47230", 1)
    s.line(ix + 92, iy + 102, ix + 118, iy + 102, "#00b894", 1)
    s.text(ix + 121, iy + 48, "head row", 9, anchor="start", color=INK2)
    s.text(ix + 121, iy + 106, "foot row", 9, anchor="start", color=INK2)
    s.text(ix + iw / 2, iy + ih + 16, "the camera image", 10, color=INK2)
    s.lines(ix, iy + ih + 42, ["Foot row → floor position.", "The box height must match a",
                               "1.70 m person standing there:", "many people fix h and θ."], 10, anchor="start",
            gap=14, first_weight=400, color=INK2)
    return s.render()


def metrics_illustration() -> str:
    s = Svg(680, 262, "met")
    zx, zy, zw, zh, scale = 10, 12, 330, 210, 34.0       # 34 px per metre
    s.add(f'<rect x="{zx}" y="{zy}" width="{zw}" height="{zh}" fill="{WASH}" stroke="{AXIS}"/>')
    people = [(1.2, 1.0, "s"), (1.9, 1.3, "s"), (3.6, 1.1, "w"), (5.6, 0.9, "w"), (7.6, 1.6, "s"), (8.3, 1.2, "s"),
              (2.6, 3.3, "w"), (4.4, 3.9, "w"), (5.05, 4.1, "w"), (6.9, 3.6, "s"), (1.3, 5.3, "s"), (8.9, 5.2, "w"),
              (3.6, 4.9, "r"), (6.2, 5.5, "s")]
    radius = {"s": 0.5, "w": 0.8, "r": 1.2}
    pts = np.array([(x, y) for x, y, _ in people])
    r = np.array([radius[m] for *_, m in people])
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(d, np.inf)
    conflict = (d < r[None, :]).any(1)
    for (x, y, m), rr in zip(people, r):
        s.add(f'<circle cx="{zx + x * scale:.1f}" cy="{zy + y * scale:.1f}" r="{rr * scale:.1f}" fill="none" '
              f'stroke="{AXIS}" stroke-width="1"/>')
    for (x, y, m), c in zip(people, conflict):
        s.add(f'<circle cx="{zx + x * scale:.1f}" cy="{zy + y * scale:.1f}" r="5" fill="{"#dc3c3d" if c else INK}" '
              f'stroke="#ffffff" stroke-width="2"/>')
    s.text(zx + zw / 2, zy + zh + 16, "top view of a zone: people (dots) and their personal space (circles)", 10,
           color=INK2)
    lx = 366
    s.add(f'<circle cx="{lx + 5}" cy="20" r="5" fill="{INK}"/>')
    s.text(lx + 16, 24, "person", 10.5, anchor="start")
    s.add(f'<circle cx="{lx + 85}" cy="20" r="5" fill="#dc3c3d"/>')
    s.text(lx + 96, 24, "inside another person's circle", 10.5, anchor="start")
    s.lines(lx, 52, ["Personal radius by motion: 0.5 m standing, 0.8 m walking,",
                     "1.2 m running (personal_space in settings.yaml)."], 10.5, anchor="start", gap=15,
            first_weight=400, color=INK)
    gx, gy, gw, gh = lx + 10, 96, 280, 104
    s.line(gx, gy + gh, gx + gw, gy + gh, AXIS)
    s.line(gx, gy, gx, gy + gh, AXIS)
    R = 0.7
    xs = np.linspace(0, 2.0, 60)
    ys = np.exp(-xs ** 2 / R ** 2)
    path = " L".join(f"{gx + x / 2.0 * gw:.1f} {gy + gh - y * (gh - 8):.1f}" for x, y in zip(xs, ys))
    s.add(f'<path d="M{path}" fill="none" stroke="#6a4ce2" stroke-width="2" stroke-linecap="round"/>')
    for t in (0, 0.5, 1.0, 1.5, 2.0):
        s.text(gx + t / 2.0 * gw, gy + gh + 13, f"{t:g} m", 9, color=INK2)
    s.text(gx + 0.7 / 2.0 * gw + 4, gy + gh - np.exp(-1) * (gh - 8) - 6, "R = 0.7 m", 9.5, anchor="start",
           color=INK2)
    s.lines(gx + gw / 2 + 10, gy + 18, ["Local density kernel", "exp(−d²/R²) / (πR²) per person"], 10,
            anchor="start", gap=14, first_weight=600, color=INK2)
    s.lines(gx - 10, gy + gh + 30, ["A person's local density adds this up over everyone nearby (self",
                                    "included); the zone reports the 90th percentile of its people."], 9.5,
            anchor="start", gap=13, first_weight=400, color=INK2)
    return s.render()
