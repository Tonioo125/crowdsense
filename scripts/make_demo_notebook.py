"""Create notebooks/05_demo_pipeline.ipynb: how the detector works, and the demo pipeline on videos.

Usage:  python scripts/make_demo_notebook.py
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/05_demo_pipeline.ipynb"
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
cells = []

# --------------------------------------------------------------------------------------------------------------------
cells.append(md(r"""# 05 · Demo: how the CrowdSense detector works

This is the project **demo**. It uses the best detector trained so far (chosen automatically by minival AP50) and
shows, in three parts:

1. **How the model works**, step by step on one video frame: input → features → the two output maps → peaks →
   boxes → people count.
2. **From people to a crowd level**: foot points → floor (metres) → density, local density, proximity, occupancy → level.
3. **The demo pipeline on video**: every frame goes through all of the above, and a dashboard video is written to
   `OUT_DIR` (`<clip>_demo.mp4` for PowerPoint and media players, `<clip>_demo.webm` for browsers and VS Code).

For **live** video (a camera, a phone or a stream, or a file played in real time), use `06_live_demo.ipynb`: the same
pipeline and dashboard, shown in a window as the frames arrive.

**Demo footage.** Three public preview clips from the MOTChallenge benchmark (downloaded automatically, about 25 MB;
© MOTChallenge, CC BY-NC-SA 3.0): **MOT17-04** (pedestrian street seen from above), **MOT20-01** (station
concourse) and **MOT20-03** (dense crowd on a square at night). The detector never saw them: it was trained on COCO
photos only. To use your own footage, add the file to `VIDEOS`; for a calibrated camera, add its YAML to `CAMERAS`.

**Self-contained.** The project's modules are in `src/crowdsense/` (the command `crowdsense-run` uses them). To keep
every step visible, this notebook has its own short versions of the same formulas and reads the same
`configs/settings.yaml`, so the metrics and levels match. Only the **tracker is simpler here** (nearest-neighbour
matching on the floor, good enough to measure walking speeds); `src/crowdsense/tracker.py` is the full Kalman +
Hungarian tracker.
"""))

cells.append(code(r"""RUN_NAME = "auto"            # "auto": the finished run with the best minival AP50; or a run folder name
RUNS_DIR = "runs/detector"
SETTINGS = "configs/settings.yaml"
VIDEOS = ["data/demo_videos/MOT17-04-raw.webm",   # pedestrian street seen from above
          "data/demo_videos/MOT20-01-raw.webm",   # station concourse
          "data/demo_videos/MOT20-03-raw.webm"]   # dense crowd at night
DOWNLOAD_DEMO_VIDEOS = True  # fetch missing MOTChallenge preview clips (*-raw.webm) from motchallenge.net
CAMERAS = {}                 # optional: video file stem -> camera YAML; other videos are calibrated from the people
EXPLAIN_VIDEO = 1            # index in VIDEOS of the clip used in Parts 1 and 2
MAX_SECONDS = 30.0           # processed per video
DETECT_SIZE = 0              # long side of the network input in pixels, 0 for the size recommended by the model card
CALIB_SECONDS = 4.0          # footage used to estimate the floor when there is no camera YAML
HFOV_DEG = 60.0              # assumed horizontal field of view for that estimate
PERSON_HEIGHT_M = 1.70       # assumed height of a standing person
MAX_FLOOR_M_PER_PX = 0.15    # the estimated zone ends where one pixel covers more floor than this (metres)
WRITE_WEBM = True            # also write a .webm copy (plays in browsers and VS Code)
OUT_DIR = "runs/demo"
DEVICE = "cuda"
""", metadata={"tags": ["parameters"]}))

cells.append(code(r"""import json
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree

try:
    from IPython.display import display
except ImportError:  # plain Python
    display = print


def find_root() -> Path:
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


root = find_root()
out_dir = root / OUT_DIR
out_dir.mkdir(parents=True, exist_ok=True)
dev = torch.device(DEVICE if DEVICE != "cuda" or torch.cuda.is_available() else "cpu")
settings = yaml.safe_load((root / SETTINGS).read_text())
LEVELS = ["OK", "BUSY", "CROWDED", "CRITICAL"]
LEVEL_HEX = {"OK": "#2a9d8f", "BUSY": "#e9c46a", "CROWDED": "#f4a261", "CRITICAL": "#e63946"}
MOTIONS = ["standing", "walking", "running"]
MOTION_HEX = {"standing": "#a8dadc", "walking": "#4cc9f0", "running": "#f72585"}
CONFLICT_HEX = "#ff4d4d"
OUTSIDE_HEX = "#969696"


def hex2rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def hex2bgr(h):
    return hex2rgb(h)[::-1]


# demo clips: download the MOTChallenge preview videos if they are missing
for v in VIDEOS:
    p = root / v
    if not p.exists() and DOWNLOAD_DEMO_VIDEOS and p.name.endswith("-raw.webm"):
        p.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://motchallenge.net/sequenceVideos/{p.name}"
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, p)
missing = [v for v in VIDEOS if not (root / v).exists()]
assert not missing, f"videos not found: {missing}"

# the finished runs; the best one by minival AP50
runs = []
for d in sorted((root / RUNS_DIR).iterdir()):
    if (d / "summary.json").exists() and (d / "detector.torchscript.pt").exists():
        s = json.loads((d / "summary.json").read_text())
        runs.append({"run": d.name, "minival_AP50": s["minival_AP50"], "test_AP50": s["test_AP50"],
                     "best_epoch": s["best_epoch"], "params_M": s["params_M"]})
runs = pd.DataFrame(runs).set_index("run").sort_values("minival_AP50", ascending=False)
run_name = runs.index[0] if RUN_NAME == "auto" else RUN_NAME
run_dir = root / RUNS_DIR / run_name
display(runs.round(4))
print(f"using run: {run_name}")
"""))

cells.append(code(r"""card = json.loads((run_dir / "model_card.json").read_text())
detector = torch.jit.load(str(run_dir / card["files"]["torchscript"]), map_location=dev).eval()
net = detector.net                      # the network inside the exported file: backbone + FPN + heads
SIZE = DETECT_SIZE or card["input"]["recommended_size"]
STRIDE, TOPK, THR = 4, card["output"]["K"], card["score_threshold"]
print(f"{card['architecture']}\ntrained from scratch: {card['trained_from_scratch']} · best epoch "
      f"{card['best_epoch']} · {card['speed']['params (M)']:.2f} M parameters · input {SIZE} px · score threshold "
      f"{THR:.3f} · minival AP50 {card['metrics']['minival']['AP50']:.3f}")
"""))

# --------------------------------------------------------------------------------------------------------------------
cells.append(md(r"""## Part 1 · How the model works, step by step
The detector is **CenterNet/TTFNet-style**: it does not slide boxes over the image. It marks the **centre of every
person** on a heatmap and, at each centre, predicts the **distances to the four sides** of that person's box.
Everything below runs on one frame of the explanation clip.

### Step 1 · Input
The frame is resized so its long side is the network input size, then padded at the bottom and right with grey
(value 114) to a square. The padding is ignored afterwards.
"""))

cells.append(code(r"""def letterbox(frame_bgr, size):
    h, w = frame_bgr.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, s, (nh, nw)


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    info = (cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


def read_frame(path, index):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    assert ok, f"cannot read frame {index} of {path}"
    return frame


explain_path = root / VIDEOS[EXPLAIN_VIDEO]
fps0, W0, H0, n0 = video_info(explain_path)
frame_index = n0 // 2
frame = read_frame(explain_path, frame_index)
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
canvas, scale, (nh, nw) = letterbox(frame, SIZE)

fig, axes = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [1.6, 1]})
axes[0].imshow(rgb)
axes[0].set_title(f"video frame: {W0}x{H0} px ({explain_path.stem}, frame {frame_index})")
axes[1].imshow(canvas)
axes[1].add_patch(Rectangle((0, 0), nw, nh, fill=False, ec="cyan", lw=1.5))
axes[1].set_title(f"network input: {SIZE}x{SIZE} (scale {scale:.2f}, grey padding)")
for ax in axes:
    ax.axis("off")
fig.tight_layout()
plt.show()
"""))

cells.append(md(r"""### Step 2 · Features
The backbone (a small CSP-ResNet, trained from scratch) turns pixels into feature maps. Each stage halves the
resolution and sees a larger part of the image: early stages respond to edges and texture, later ones to body parts
and whole people. An FPN then merges the deep, coarse maps back into a fine map at **stride 4** (one cell per 4×4
input pixels), where the two heads make their predictions. Shown: the mean activation strength of each stage.
"""))

cells.append(code(r"""@torch.no_grad()
def to_input(img_rgb):
    return (torch.from_numpy(img_rgb).permute(2, 0, 1)[None].to(dev).float() - detector.mean) / detector.std


@torch.no_grad()
def stage_maps(img_rgb):
    c2 = net.stage1(net.stem(to_input(img_rgb)))
    c3 = net.stage2(c2)
    c4 = net.stage3(c3)
    c5 = net.spp(net.stage4(c4))
    return {"stage 1 · stride 4\nedges, texture": c2, "stage 2 · stride 8\nparts of people": c3,
            "stage 3 · stride 16\npeople": c4, "stage 4 + SPP · stride 32\npeople and context": c5}


def valid_part(m):
    # the part of a map that covers the frame (not the padding)
    return m[:max(1, round(m.shape[0] * nh / SIZE)), :max(1, round(m.shape[1] * nw / SIZE))]


maps = stage_maps(canvas)
fig, axes = plt.subplots(1, len(maps), figsize=(20, 3.6))
for ax, (name, t) in zip(axes, maps.items()):
    m = valid_part(t[0].abs().mean(0).float().cpu().numpy())
    ax.imshow(m, cmap="viridis", vmin=np.percentile(m, 1), vmax=np.percentile(m, 99))
    ax.set_title(f"{name}\n{t.shape[1]} channels, {t.shape[3]}x{t.shape[2]} cells", fontsize=10)
    ax.axis("off")
fig.tight_layout()
plt.show()
"""))

cells.append(md(r"""### Step 3 · The two outputs
At every cell of the stride-4 grid the network predicts:
- a **centre score** in [0, 1]: how likely it is that a person's centre lies in this cell (the *heatmap*);
- **four distances** (left, top, right, bottom, in input pixels) from the cell to the sides of that person's box.

Left: the heatmap over the frame. Middle: the box height predicted at each cell (top + bottom distance), shown where
the heatmap is above 0.05; it shrinks with distance from the camera. Right: a zoom on the raw grid (white frame).
"""))

cells.append(code(r"""@torch.no_grad()
def network(img_rgb):
    hm_logits, reg = net(to_input(img_rgb))
    return hm_logits.sigmoid(), reg


heat, reg = network(canvas)
hm = valid_part(heat[0, 0].cpu().numpy())
height_map = valid_part((reg[0, 1] + reg[0, 3]).cpu().numpy()) / scale   # frame pixels

# zoom window: the 32x24-cell part of the grid with the most heat
win_w, win_h = 32, 24
crowded = cv2.blur(hm.astype(np.float32), (win_w, win_h))
zy, zx = np.unravel_index(np.argmax(crowded), crowded.shape)
y0 = int(np.clip(zy - win_h // 2, 0, max(0, hm.shape[0] - win_h)))
x0 = int(np.clip(zx - win_w // 2, 0, max(0, hm.shape[1] - win_w)))
zoom = hm[y0:y0 + win_h, x0:x0 + win_w]
cell = STRIDE / scale  # one cell in frame pixels

fig, axes = plt.subplots(1, 3, figsize=(20, 4.6))
axes[0].imshow(rgb)
axes[0].imshow(cv2.resize(hm, (W0, H0)), cmap="inferno", alpha=0.6, vmin=0, vmax=1)
axes[0].add_patch(Rectangle((x0 * cell, y0 * cell), win_w * cell, win_h * cell, fill=False, ec="white", lw=1.5))
axes[0].set_title(f"centre heatmap: {hm.shape[1]}x{hm.shape[0]} cells over the frame")
im = axes[1].imshow(np.where(hm > 0.05, height_map, np.nan), cmap="plasma")
plt.colorbar(im, ax=axes[1], fraction=0.03, label="predicted box height (px)")
axes[1].set_title("predicted box height where the heatmap > 0.05")
axes[2].imshow(zoom, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
axes[2].set_title("zoom: each square is one cell (4x4 input pixels)")
for ax in axes:
    ax.axis("off")
fig.tight_layout()
plt.show()
"""))

cells.append(md(r"""### Step 4 · From heatmap to people: peaks
A person is a **local maximum** of the heatmap. A 3×3 max-pool keeps a cell only if it is the largest among its
8 neighbours, which removes the duplicates around each centre without the box-overlap NMS of classic detectors.
The `TOPK` strongest peaks are kept, and of those, the ones above the **score threshold** (chosen on minival for the
best F1) are the people.

One duplicate survives the max-pool: a half-hidden person sometimes gets two peaks, one for the whole body and one
for the upper body, with one box inside the other and both starting at the same head. The pipeline drops the weaker
of the two (`remove_second_boxes`, switched by `remove_second_boxes` in `configs/settings.yaml`); otherwise the pair
looks like two people almost touching and inflates the local density.
"""))

cells.append(code(r"""def decode(heat, reg, stride=4, topk=500):
    # The decoding of 02_train_detector.ipynb (also inside detector.torchscript.pt), plus the peak cell centres.
    b, _, h, w = heat.shape
    peaks = heat * (F.max_pool2d(heat, 3, 1, 1) == heat).to(heat.dtype)  # local maxima only
    k = min(topk, h * w)
    scores, idx = peaks.reshape(b, -1).topk(k)
    ys = torch.div(idx, w, rounding_mode="floor").to(heat.dtype)
    xs = (idx % w).to(heat.dtype)
    cx, cy = (xs + 0.5) * stride, (ys + 0.5) * stride                      # cell centre in input pixels
    r = reg.reshape(b, 4, -1).gather(2, idx.unsqueeze(1).expand(b, 4, k))   # (l, t, r, b) at each peak
    boxes = torch.stack([cx - r[:, 0], cy - r[:, 1], cx + r[:, 2], cy + r[:, 3]], dim=2)
    return boxes, scores, torch.stack([cx, cy], dim=2)


boxes_in, scores_t, centres_in = decode(heat, reg, STRIDE, TOPK)
scores_all = scores_t[0].cpu().numpy()
keep = scores_all >= THR

full = heat[0, 0].cpu().numpy()
is_peak = valid_part((full == F.max_pool2d(heat, 3, 1, 1)[0, 0].cpu().numpy()) & (full > 0.05))
py, px = np.nonzero(is_peak[y0:y0 + win_h, x0:x0 + win_w])
above = zoom[py, px] >= THR

fig, axes = plt.subplots(1, 2, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
axes[0].imshow(zoom, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
axes[0].scatter(px[above], py[above], s=90, facecolors="none", edgecolors="lime", lw=2,
                label=f"peak above the threshold ({THR:.2f}) = a person")
axes[0].scatter(px[~above], py[~above], s=40, facecolors="none", edgecolors="silver", lw=1, label="weaker peak")
axes[0].legend(loc="lower right", fontsize=9, framealpha=0.9)
axes[0].set_title("the zoom again: local maxima after the 3x3 max-pool")
axes[0].axis("off")
axes[1].hist(scores_all[scores_all > 0.01], bins=60, color="#4cc9f0")
axes[1].axvline(THR, color="green", lw=2)
axes[1].set_yscale("log")
axes[1].set(xlabel="peak score", ylabel="peaks",
            title=f"scores of the top-{TOPK} peaks: {keep.sum()} above the threshold = {keep.sum()} people")
fig.tight_layout()
plt.show()
"""))

cells.append(md(r"""### Step 5 · Boxes
Each kept peak becomes a box: the cell centre minus the predicted left/top distances and plus the right/bottom
distances, scaled back to frame pixels. Left: the four predicted distances (yellow arrows) from each centre cell (red)
for the people in a crop. The last line checks that this step-by-step decoding gives **exactly** the detections of
the exported model file used by the rest of the project.
"""))

cells.append(code(r"""keep_t = torch.from_numpy(keep).to(dev)
boxes = (boxes_in[0][keep_t] / scale).cpu().numpy()
centres = (centres_in[0][keep_t] / scale).cpu().numpy()
scores = scores_all[keep]
raw_boxes = boxes.copy()                      # before clipping to the frame, for the arrows
boxes[:, 0::2] = boxes[:, 0::2].clip(0, W0)
boxes[:, 1::2] = boxes[:, 1::2].clip(0, H0)

# a crop around the tallest person
t = np.argmax(boxes[:, 3] - boxes[:, 1])
cw, ch = 0.34 * W0, 0.52 * H0
cx0 = float(np.clip(centres[t, 0] - cw / 2, 0, W0 - cw))
cy0 = float(np.clip(centres[t, 1] - ch / 2, 0, H0 - ch))
cx1, cy1 = cx0 + cw, cy0 + ch

fig, axes = plt.subplots(1, 2, figsize=(18, 6.2), gridspec_kw={"width_ratios": [1, 1.45]})
axes[0].imshow(rgb)
for (x1, y1, x2, y2), (gx, gy) in zip(raw_boxes, centres):
    if not (cx0 <= gx <= cx1 and cy0 <= gy <= cy1):
        continue
    axes[0].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=1.5))
    for tx, ty in ((x1, gy), (x2, gy), (gx, y1), (gx, y2)):
        axes[0].add_patch(FancyArrowPatch((gx, gy), (tx, ty), arrowstyle="->", mutation_scale=9, color="yellow", lw=1.1))
    axes[0].plot(gx, gy, "s", color="red", ms=4)
axes[0].set_xlim(cx0, cx1)
axes[0].set_ylim(cy1, cy0)
axes[0].set_title("centre cell (red) + predicted distances l, t, r, b (yellow) = box (green)")
axes[0].axis("off")
axes[1].imshow(rgb)
for (x1, y1, x2, y2), s in zip(boxes, scores):
    axes[1].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=plt.cm.viridis(s), lw=1.2))
axes[1].plot((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3], "o", color="cyan", ms=2.5)
axes[1].add_patch(Rectangle((cx0, cy0), cw, ch, fill=False, ec="white", ls="--"))
axes[1].set_title(f"all detections: {len(boxes)} people (box colour = score), foot points in cyan")
axes[1].axis("off")
fig.tight_layout()
plt.show()

with torch.no_grad():
    ts_boxes, ts_scores = detector(torch.from_numpy(canvas).permute(2, 0, 1)[None].to(dev))
ts_keep = ts_scores[0] >= THR
assert int(ts_keep.sum()) == len(boxes) and torch.allclose(ts_boxes[0][ts_keep], boxes_in[0][keep_t], atol=1e-3), \
    "the step-by-step decoding differs from the exported model"
print(f"check passed: the step-by-step decoding gives the same {len(boxes)} boxes as {card['files']['torchscript']}")
"""))

# --------------------------------------------------------------------------------------------------------------------
cells.append(md(r"""## Part 2 · From people to a crowd level
The detector gives boxes in pixels; a crowd level needs **metres**.

1. **Floor mapping.** The bottom centre of each box (the foot point) is mapped onto the floor with a homography.
   A calibrated camera has one in its YAML (`configs/cameras/*.yaml`: floor points with known positions). These
   clips have no calibration, so the camera is **estimated from the people** in the first `CALIB_SECONDS` seconds: standing people are about
   `PERSON_HEIGHT_M` tall and look taller the closer they are, which fixes the horizon and the camera height (given an
   assumed field of view, `HFOV_DEG`; see notebook 04). The zone is the visible floor from the bottom of the image to
   a little beyond most of the people, but only as far as one pixel covers at most `MAX_FLOOR_M_PER_PX` (15 cm) of
   floor: farther away, the distances between people (0.5 to 1.2 m matter here) and their speeds cannot be measured.
   When a person's legs are hidden (the box is clearly shorter than an average person standing there), they are
   placed on the floor by their head instead.
2. **Motion** (video only). People are followed from frame to frame (placeholder tracker) and their speed is the
   slope of their floor position over the last second: standing < 0.3 m/s ≤ walking < 2.2 m/s ≤ running.
3. **Metrics per zone** (`configs/settings.yaml`): **density** = people per m²; **local density** = density around
   each person (Gaussian kernel, R = 0.7 m), 90th percentile over the zone, which catches dense spots;
   **proximity** = share of people inside someone else's personal radius (0.5 / 0.8 / 1.2 m for standing /
   walking / running), counted only in spots with a local density of at least 1.5 people/m²; **occupancy** =
   personal space needed (0.75 / 2.3 / 4.0 m² per person) divided by the zone area. Each metric has thresholds for
   BUSY, CROWDED and CRITICAL; the zone level is the worst of the four.
"""))

cells.append(code(r"""def foot_points(boxes):
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1) if len(boxes) else np.zeros((0, 2))


class FloorMap:
    # Image pixels <-> floor metres through a homography H (image -> floor). With a camera model, H_head maps the
    # image to the floor through the plane at head height, so people whose legs are hidden can be placed by their head.

    def __init__(self, H, horizon=None, H_head=None):
        self.H, self.H_inv, self.horizon, self.H_head = np.asarray(H, float), np.linalg.inv(H), horizon, H_head

    @staticmethod
    def _apply(M, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        p = np.c_[pts, np.ones(len(pts))] @ M.T
        return p[:, :2] / p[:, 2:3]

    def to_floor(self, uv):
        return self._apply(self.H, uv)

    def to_image(self, xz):
        return self._apply(self.H_inv, xz)

    def place(self, boxes, short=0.15):
        # Floor position of each person: from the foot point, or, when the box is more than `short` shorter than an
        # average person standing there (legs hidden by others or cut off by the frame), from the head.
        feet = foot_points(boxes)
        xz, from_head = self.to_floor(feet), np.zeros(len(feet), bool)
        if self.H_head is not None and len(feet):
            heads = np.c_[feet[:, 0], boxes[:, 1]]
            ok = heads[:, 1] > self.horizon + 2
            xz_head = np.full_like(xz, np.nan)
            xz_head[ok] = self._apply(self.H_head, heads[ok])
            v_feet = np.full(len(feet), np.nan)
            v_feet[ok] = self.to_image(xz_head[ok])[:, 1]     # where the feet of an average person with this head are
            from_head[ok] = boxes[ok, 3] < v_feet[ok] - short * (v_feet[ok] - boxes[ok, 1])
            xz[from_head], feet[from_head, 1] = xz_head[from_head], v_feet[from_head]
        return xz, feet, from_head


class GroundCamera:
    # Pinhole camera `height` m above a flat floor, pitched down by `pitch` rad, no roll (as in notebook 04).

    def __init__(self, img_w, img_h, pitch, height, hfov_deg=HFOV_DEG):
        self.f = (img_w / 2) / np.tan(np.radians(hfov_deg) / 2)
        self.cx, self.cy, self.pitch, self.height = img_w / 2, img_h / 2, pitch, height
        self.K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    def plane(self, y=0.0):
        # the horizontal plane y metres above the floor: (X, Z, 1) -> image pixels
        s, c, d = np.sin(self.pitch), np.cos(self.pitch), self.height - y
        return self.K @ np.array([[1, 0, 0], [0, -s, d * c], [0, c, d * s]])

    @property
    def horizon(self):
        return self.cy - self.f * np.tan(self.pitch)

    def floor_map(self, person_h=PERSON_HEIGHT_M):
        return FloorMap(np.linalg.inv(self.plane(0.0)), horizon=self.horizon, H_head=np.linalg.inv(self.plane(person_h)))


def standing(boxes, img_h):
    # People who are probably standing upright and fully visible: tall, narrow boxes that do not touch the frame edge.
    bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    return (bh / np.maximum(bw, 1) >= 1.8) & (boxes[:, 1] > 3) & (boxes[:, 3] < img_h - 3) & (bh >= 12)


def calibrate_from_people(boxes, img_w, img_h, person_h=PERSON_HEIGHT_M, hfov_deg=HFOV_DEG, occluded=0.10):
    # Fit pitch and height so that people of average height fit their boxes (Hoiem et al. 2006; notebook 04).
    # In a crowd many people have their legs hidden: their boxes end above their feet, so they look shorter and further
    # away, which flattens the fit. Hiding only ever makes people look shorter, so people more than `occluded` (10 %)
    # shorter than the fit predicts are dropped and the fit is repeated (as in src/crowdsense/geometry.py).
    b = boxes[standing(boxes, img_h)]
    assert len(b) >= 10, f"only {len(b)} standing people found, 10 needed: use a camera YAML instead"
    feet, top, h = foot_points(b), b[:, 1], b[:, 3] - b[:, 1]
    a, c = np.polyfit(feet[:, 1], h, 1)  # box height = a * foot row + c
    assert a > 0, "people do not look taller closer to the camera: use a camera YAML instead"
    f = (img_w / 2) / np.tan(np.radians(hfov_deg) / 2)
    p0 = [float(np.clip(np.arctan2(img_h / 2 + c / a, f), -0.15, 1.3)), float(np.log(np.clip(person_h / a, 0.5, 80)))]

    def residuals(p, use=slice(None)):
        cam = GroundCamera(img_w, img_h, p[0], np.exp(p[1]), hfov_deg)
        xz = FloorMap._apply(np.linalg.inv(cam.plane(0.0)), feet[use])
        return (FloorMap._apply(cam.plane(person_h), xz)[:, 1] - top[use]) / h[use]   # head row of a person there

    fit = dict(loss="soft_l1", f_scale=0.1, bounds=([-0.2, np.log(0.3)], [1.4, np.log(100.0)]))
    sol = least_squares(residuals, p0, **fit)
    use = np.ones(len(b), bool)
    for _ in range(4):
        keep = residuals(sol.x) > -occluded          # negative: the box is shorter than a person standing there
        if keep.sum() < 10 or (keep == use).all():
            break
        use = keep
        sol = least_squares(residuals, sol.x, args=(use,), **fit)
    cam = GroundCamera(img_w, img_h, sol.x[0], float(np.exp(sol.x[1])), hfov_deg)
    return cam, float(np.median(np.abs(residuals(sol.x, use)))), int(use.sum())


def polygon_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def merged(base, override):
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = merged(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


class Zone:
    def __init__(self, name, polygon, floor, overrides=None):
        self.name, self.polygon, self.cfg = name, np.asarray(polygon, float), merged(settings, overrides)
        self.area = polygon_area(self.polygon)
        self.polygon_img = floor.to_image(self.polygon)
        self._path = MplPath(self.polygon)

    def contains(self, xz):
        return self._path.contains_points(xz) if len(xz) else np.zeros(0, bool)


def visible_floor_zone(floor, people_floor, img_w, img_h, max_depth=40.0):
    # The image from the bottom edge up to a little beyond most people (90th percentile of distance), but only as far
    # as one pixel covers at most MAX_FLOOR_M_PER_PX of floor, mapped to the floor.
    v_limit = floor.horizon + 0.06 * img_h
    rows = np.arange(img_h - 1.0, max(v_limit, 1.0), -1.0)
    z = floor.to_floor(np.c_[np.full(len(rows), img_w / 2), rows])[:, 1]
    coarse = np.flatnonzero(np.abs(np.diff(z)) > MAX_FLOOR_M_PER_PX)
    z_res = z[coarse[0]] if len(coarse) else z[-1]
    z_people = 1.15 * np.quantile(people_floor[:, 1], 0.9) + 1.0 if len(people_floor) else np.inf
    z_far = min(z_people, max_depth, z_res)
    v_far = float(np.clip(floor.to_image([[0.0, z_far]])[0, 1], max(v_limit, 0.0), img_h - 1))
    corners = np.array([[0, v_far], [img_w, v_far], [img_w, img_h], [0, img_h]], float)
    return Zone("visible floor", floor.to_floor(corners), floor)


def load_camera_yaml(path, img_w=None, img_h=None):
    # A camera file from configs/cameras, in any of its three forms: a camera `model` (height, tilt and field of view;
    # it also places people whose legs are hidden by their head), a ready `homography` (image pixels -> floor metres)
    # or `calibration` point pairs. Frames of another size than the file's `image_size` (a half-size preview video,
    # say) are scaled to it.
    cfg = yaml.safe_load(Path(path).read_text())
    w0, h0 = cfg.get("image_size") or (img_w, img_h)
    w, h = img_w or w0, img_h or h0
    if cfg.get("model"):
        m = cfg["model"]
        floor = GroundCamera(w, h, np.radians(m["tilt_deg"]), m["height_m"], m.get("hfov_deg", HFOV_DEG)).floor_map()
    else:
        if cfg.get("homography") is not None:
            H = np.array(cfg["homography"], float)
        else:
            cal = cfg["calibration"]
            H, _ = cv2.findHomography(np.array(cal["image_points"], float), np.array(cal["world_points"], float), 0)
        if w0 and w and (w0, h0) != (w, h):
            H = H @ np.diag([w0 / w, h0 / h, 1.0])     # pixels of this video -> pixels of the calibrated frame
        floor = FloorMap(H)
    return floor, [Zone(z["name"], z["polygon"], floor, z.get("overrides")) for z in cfg.get("zones") or []]
"""))

cells.append(code(r"""class PlaceholderTracker:
    # PLACEHOLDER for the project's tracker (Kalman + Hungarian). Each track smooths its floor position with an
    # alpha-beta filter (a fixed-gain Kalman filter with constant velocity). Detections are matched to the predicted
    # positions by minimum total distance (Hungarian algorithm) within a gate of about half a metre; a foot point that
    # jumps further (e.g. when the legs get hidden) starts a new track instead of producing a false speed.
    # Returns the track ids and the smoothed positions. Only meant to measure walking speeds in this demo.

    def __init__(self, gate_m=0.5, gate_growth=1.5, max_age_s=0.5, alpha=0.25, beta=0.02):
        self.gate_m, self.gate_growth, self.max_age_s, self.alpha, self.beta = gate_m, gate_growth, max_age_s, alpha, beta
        self.tracks, self.next_id = {}, 0  # id -> (time, smoothed position, velocity)

    def update(self, t, pts):
        self.tracks = {i: tr for i, tr in self.tracks.items() if t - tr[0] <= self.max_age_s}
        live, ids, out = list(self.tracks), np.full(len(pts), -1, int), np.array(pts, float).reshape(-1, 2)
        if live and len(pts):
            dt = np.array([t - self.tracks[i][0] for i in live])
            pred = np.array([self.tracks[i][1] + self.tracks[i][2] * d for i, d in zip(live, dt)])
            gate = self.gate_m + self.gate_growth * dt
            cost = np.linalg.norm(pred[:, None] - out[None], axis=2)
            for a, b in zip(*linear_sum_assignment(np.where(cost <= gate[:, None], cost, 1e6))):
                if cost[a, b] <= gate[a]:
                    r = out[b] - pred[a]
                    vel = self.tracks[live[a]][2] + self.beta * r / max(dt[a], 1e-6)
                    ids[b], out[b] = live[a], pred[a] + self.alpha * r
                    self.tracks[live[a]] = (t, out[b].copy(), vel)
        for j in np.flatnonzero(ids < 0):
            ids[j], self.next_id = self.next_id, self.next_id + 1
            self.tracks[ids[j]] = (t, out[j].copy(), np.zeros(2))
        return ids, out


class SpeedEstimator:
    # Velocity = least-squares slope of the floor position over the last `window_s` (much less noisy than the two
    # end points: far from the camera one pixel is tens of cm of floor), speed smoothed with an EMA. Tracks shorter
    # than `min_span` of the window have no speed yet and count as standing. Interface as in tests/test_motion.py.

    def __init__(self, window_s=1.0, ema_alpha=0.4, stale_s=2.0, min_span=0.7):
        self.window_s, self.alpha, self.stale_s, self.min_span = window_s, ema_alpha, stale_s, min_span
        self._hist, self._speed, self._vel = {}, {}, {}

    def update(self, t, ids, pts):
        for i, p in zip(ids, np.asarray(pts, float)):
            h = self._hist.setdefault(i, deque())
            h.append((t, p))
            while t - h[0][0] > self.window_s:
                h.popleft()
            if h[-1][0] - h[0][0] >= self.min_span * self.window_s:
                ts = np.array([a for a, _ in h])
                ps = np.array([b for _, b in h])
                tc = ts - ts.mean()
                v = tc @ (ps - ps.mean(0)) / (tc @ tc)
                s = float(np.linalg.norm(v))
                self._speed[i] = s if i not in self._speed else (1 - self.alpha) * self._speed[i] + self.alpha * s
                self._vel[i] = v
        for i in [i for i, h in self._hist.items() if t - h[-1][0] > self.stale_s]:
            self._hist.pop(i), self._speed.pop(i, None), self._vel.pop(i, None)
        return {i: self._speed.get(i, 0.0) for i in ids}

    def velocity(self, i):
        return self._vel.get(i, np.zeros(2))


def classify(speed, cfg=settings):
    m = cfg["motion"]
    return "standing" if speed < m["walking"] else "walking" if speed < m["running"] else "running"


def level_of(value, bounds):
    return int(sum(value >= b for b in bounds))


METRICS = ("density", "local_density", "proximity", "occupancy")


def local_densities(pts, radius):
    # Density (people/m²) around each person: Gaussian kernel exp(-d²/R²) / (pi R²) summed over everyone, self included.
    if not len(pts):
        return np.zeros(0)
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / radius**2).sum(1) / (np.pi * radius**2)


def zone_metrics(pts, motions, zone):
    # The four metrics of one zone, as in src/crowdsense/metrics.py and configs/settings.yaml.
    cfg = zone.cfg
    n, ps = len(pts), cfg["personal_space"]
    ld = cfg.get("local_density", {"radius": 0.7, "quantile": 0.9})
    local = local_densities(np.asarray(pts, float).reshape(-1, 2), ld["radius"])
    conflict = np.zeros(n, bool)
    if n >= 2:
        radius = np.array([ps[m]["radius"] for m in motions])
        d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        conflict = (d < radius[None, :]).any(1) & (local >= cfg.get("proximity_min_local_density", 0.0))
    return {"count": n, "density": n / zone.area,
            "local_density": float(np.quantile(local, ld["quantile"])) if n else 0.0,
            "proximity": float(conflict.mean()) if n >= 2 else 0.0,
            "occupancy": sum(ps[m]["area"] for m in motions) / zone.area, "conflict": conflict}


def zone_level(m, cfg):
    by = {k: level_of(m[k], cfg["levels"][k]) for k in METRICS if k in cfg["levels"]}
    lvl = max(by.values()) if m["count"] >= cfg["min_people"] else 0
    return LEVELS[lvl], [k for k, v in by.items() if v == lvl and lvl > 0]


class Smoother:
    # EMA of the metrics across frames (smoothing_alpha); the level is taken from the smoothed values.

    def __init__(self, alpha):
        self.alpha, self.state = alpha, {}

    def __call__(self, name, m, cfg):
        keys = METRICS
        prev = self.state.get(name)
        cur = {k: m[k] if prev is None else (1 - self.alpha) * prev[k] + self.alpha * m[k] for k in keys}
        self.state[name] = cur
        level, drivers = zone_level({**cur, "count": m["count"]}, cfg)
        return {**cur, "count": m["count"], "level": level, "drivers": drivers}
"""))

cells.append(md(r"""### The explanation frame on the floor
The camera of the explanation clip, estimated from the people in its first seconds, and the frame from Part 1 on
the floor. Everyone counts as *standing* here, because one frame has no motion; the video below measures it.
"""))

cells.append(code(r"""def remove_second_boxes(b, scores, overlap=0.8, top=0.15, width=0.5):
    # Mask of the boxes to keep: a box inside a stronger one (overlap of its area), starting at the same head (tops
    # within `top` of the larger height) and about as wide is the same person boxed twice. Same rule as
    # crowdsense.tracker.remove_nested.
    keep = np.ones(len(b), bool)
    if len(b) < 2:
        return keep
    order = np.argsort(-scores, kind="stable")
    q = b[order]
    w, h = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
    area = w * h
    ix = np.clip(np.minimum(q[:, None, 2], q[None, :, 2]) - np.maximum(q[:, None, 0], q[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(q[:, None, 3], q[None, :, 3]) - np.maximum(q[:, None, 1], q[None, :, 1]), 0, None)
    first_big = area[:, None] >= area[None, :]
    same = ((ix * iy >= overlap * np.minimum(area[:, None], area[None, :]))
            & (np.abs(q[:, None, 1] - q[None, :, 1]) <= top * np.where(first_big, h[:, None], h[None, :]))
            & (np.abs(w[:, None] - w[None, :]) <= width * np.where(first_big, w[:, None], w[None, :])))
    np.fill_diagonal(same, False)
    kept = np.ones(len(q), bool)
    for j in np.flatnonzero(same.any(0)):
        if j and same[:j, j][kept[:j]].any():
            kept[j] = False
    keep[order[~kept]] = False
    return keep


@torch.no_grad()
def detect(frame_bgr):
    # One frame through the detector: boxes, scores and peak centres in frame pixels, and the heatmap.
    img, s, (h_, w_) = letterbox(frame_bgr, SIZE)
    heat_, reg_ = network(img)
    b, sc, ctr = decode(heat_, reg_, STRIDE, TOPK)
    k = sc[0] >= THR
    b = (b[0][k] / s).cpu().numpy()
    b[:, 0::2] = b[:, 0::2].clip(0, frame_bgr.shape[1])
    b[:, 1::2] = b[:, 1::2].clip(0, frame_bgr.shape[0])
    scores, centres = sc[0][k].cpu().numpy(), (ctr[0][k] / s).cpu().numpy()
    if settings.get("remove_second_boxes", True):
        keep = remove_second_boxes(b, scores)
        b, scores, centres = b[keep], scores[keep], centres[keep]
    return {"boxes": b, "scores": scores, "centres": centres,
            "heatmap": heat_[0, 0, :int(np.ceil(h_ / STRIDE)), :int(np.ceil(w_ / STRIDE))].cpu().numpy()}


def floor_from_people(boxes, img_w, img_h):
    # Camera, floor map and zone estimated from detected people (boxes pooled over a few seconds of video).
    cam, err, n_used = calibrate_from_people(boxes, img_w, img_h)
    floor = cam.floor_map()
    feet = foot_points(boxes)
    feet = feet[feet[:, 1] > cam.horizon + 0.06 * img_h]
    zones = [visible_floor_zone(floor, floor.to_floor(feet), img_w, img_h)]
    return floor, zones, (f"floor estimated from {n_used} standing people: camera {cam.height:.1f} m high, "
                          f"{np.degrees(cam.pitch):.0f}° down, head error {err:.0%} (assumed FOV {HFOV_DEG:g}°)")


class CrowdPipeline:
    # Everything after the detector, frame by frame: floor positions, tracking and speeds, then the metrics and the
    # level of each zone. Used for recorded video here and for live video in notebook 06.

    def __init__(self, floor, zones, img_h):
        self.floor, self.zones = floor, zones
        self.horizon_v = floor.horizon + 0.02 * img_h if floor.horizon is not None else -np.inf
        self.reset()

    def reset(self):
        self.tracker = PlaceholderTracker()
        self.speeds = SpeedEstimator(settings["motion"]["window_s"], settings["motion"]["ema_alpha"])
        self.smoother = Smoother(settings["smoothing_alpha"])

    def step(self, t, det):
        xz, feet, from_head = self.floor.place(det["boxes"])
        usable = feet[:, 1] > self.horizon_v              # feet right at the horizon cannot be placed on the floor
        pts = np.where(usable[:, None], xz, np.nan)
        ids = np.full(len(feet), -1)
        ids[usable], pts[usable] = self.tracker.update(t, pts[usable])   # smoothed track positions from here on
        sp = self.speeds.update(t, ids[usable], pts[usable])
        motions = np.full(len(feet), "standing", dtype=object)
        for j in np.flatnonzero(usable):
            motions[j] = classify(sp[ids[j]])
        people = [{"box": det["boxes"][j], "floor": pts[j], "feet": feet[j], "from_head": from_head[j],
                   "motion": motions[j], "conflict": False, "in_zone": False,
                   "radius": settings["personal_space"][motions[j]]["radius"],
                   "velocity": self.speeds.velocity(ids[j]) if ids[j] >= 0 else np.zeros(2)} for j in range(len(feet))]
        zstate = {}
        for zn in self.zones:
            inside = np.zeros(len(feet), bool)
            inside[usable] = zn.contains(pts[usable])
            idx = np.flatnonzero(inside)
            mz = zone_metrics(pts[idx], list(motions[idx]), zn)
            for k, j in enumerate(idx):
                people[j]["in_zone"] = True
                people[j]["conflict"] |= bool(mz["conflict"][k])
                people[j]["radius"] = zn.cfg["personal_space"][motions[j]]["radius"]
            zstate[zn.name] = {**self.smoother(zn.name, mz, zn.cfg),
                               "motions": {k: int((motions[idx] == k).sum()) for k in MOTIONS}}
        return people, zstate, max(zstate.values(), key=lambda m: LEVELS.index(m["level"]))


_floor_cache = {}


def setup_floor(path):
    # Floor map and zones: from the camera YAML if there is one, else estimated from the people in the first seconds.
    path = Path(path)
    if path in _floor_cache:
        return _floor_cache[path]
    fps, W, H, _ = video_info(path)
    if path.stem in CAMERAS:
        floor, zones = load_camera_yaml(root / CAMERAS[path.stem], W, H)
        result = (floor, zones, f"floor from {CAMERAS[path.stem]}")
    else:
        cap_ = cv2.VideoCapture(str(path))
        pooled, step = [], max(1, int(round(fps / 5)))
        for i in range(int(CALIB_SECONDS * fps)):
            ok, fr = cap_.read()
            if not ok:
                break
            if i % step == 0:
                pooled.append(detect(fr)["boxes"])
        cap_.release()
        result = floor_from_people(np.concatenate(pooled), W, H)
    _floor_cache[path] = result
    return result


def grid_step(zones):
    depth = max(np.ptp(z.polygon[:, 1]) for z in zones)
    return 2.0 if depth <= 20 else 5.0


floor0, zones0, info0 = setup_floor(explain_path)
zone0 = zones0[0]
print(info0)
print(f"zone '{zone0.name}': {zone0.area:.0f} m², {np.ptp(zone0.polygon[:, 1]):.1f} m deep")
xz0, feet0, from_head0 = floor0.place(boxes)    # feet, or the head when the legs are hidden
usable0 = feet0[:, 1] > (floor0.horizon + 0.02 * H0 if floor0.horizon is not None else -np.inf)
pts0 = np.where(usable0[:, None], xz0, np.nan)
inside0 = usable0.copy()
inside0[usable0] = zone0.contains(pts0[usable0])
m0 = zone_metrics(pts0[inside0], ["standing"] * int(inside0.sum()), zone0)
lvl0, drivers0 = zone_level(m0, zone0.cfg)
step0 = grid_step(zones0)

fig, axes = plt.subplots(1, 2, figsize=(18, 6.2), gridspec_kw={"width_ratios": [1.45, 1]})
axes[0].imshow(rgb)
(zx0, zz0), (zx1, zz1) = zone0.polygon.min(0), zone0.polygon.max(0)
clip = Polygon(zone0.polygon_img, closed=True, transform=axes[0].transData)
for x in np.arange(np.ceil(zx0 / step0) * step0, zx1, step0):
    uv = floor0.to_image(np.c_[np.full(60, x), np.linspace(zz0, zz1, 60)])
    axes[0].plot(uv[:, 0], uv[:, 1], color="yellow", lw=0.6, alpha=0.7, clip_path=clip)
for z in np.arange(np.ceil(zz0 / step0) * step0, zz1, step0):
    uv = floor0.to_image(np.c_[np.linspace(zx0, zx1, 60), np.full(60, z)])
    axes[0].plot(uv[:, 0], uv[:, 1], color="yellow", lw=0.6, alpha=0.7, clip_path=clip)
axes[0].add_patch(Polygon(zone0.polygon_img, closed=True, fill=False, ec="white", ls="--", lw=1.5))
for (x1, y1, x2, y2), ins in zip(boxes, inside0):
    axes[0].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime" if ins else "orange", lw=0.8))
for (x1, y1, x2, y2), (fx, fy), fh in zip(boxes, feet0, from_head0):
    if fh:  # legs hidden: the feet are estimated from the head (dotted line)
        axes[0].plot([(x1 + x2) / 2, fx], [y2, fy], ":", color="magenta", lw=1.2)
axes[0].plot(feet0[~from_head0, 0], feet0[~from_head0, 1], "o", color="cyan", ms=3)
axes[0].plot(feet0[from_head0, 0], feet0[from_head0, 1], "o", color="magenta", ms=3)
axes[0].set_xlim(0, W0)
axes[0].set_ylim(H0, 0)
axes[0].set_title(f"foot points (cyan; magenta = legs hidden, placed by the head), {step0:g} m floor grid (yellow),\n"
                  f"zone (white dashed); orange boxes = outside the zone")
axes[0].axis("off")
axes[1].add_patch(Polygon(zone0.polygon, closed=True, fc="#f2f2f2", ec="grey", ls="--"))
for (x, z), cf in zip(pts0[inside0], m0["conflict"]):
    axes[1].add_patch(Circle((x, z), settings["personal_space"]["standing"]["radius"], fc="none",
                             ec=CONFLICT_HEX if cf else LEVEL_HEX["OK"], lw=1))
axes[1].plot(pts0[inside0, 0], pts0[inside0, 1], "k.", ms=3)
axes[1].set_aspect("equal")
axes[1].autoscale_view()
axes[1].set(xlabel="across (m)", ylabel="distance from the camera (m)")
axes[1].set_title(f"top view: {m0['count']} people on {zone0.area:.0f} m², circles = personal space, red = too close\n"
                  f"density {m0['density']:.2f}/m² · local {m0['local_density']:.2f}/m² · proximity {m0['proximity']:.0%} · "
                  f"occupancy {m0['occupancy']:.2f}"
                  f"  →  {lvl0}" + (f" (driven by {', '.join(drivers0)})" if drivers0 else ""),
                  color="black", fontsize=10)
fig.tight_layout()
plt.show()
"""))

# --------------------------------------------------------------------------------------------------------------------
cells.append(md(r"""## Part 3 · The demo pipeline on video
Every frame: **detect** (Part 1) → **floor** → **track and measure speed** → **metrics per zone** → **level**. The
dashboard (1920×1080) has four panels:

| | |
|---|---|
| **1 · Detections** coloured by motion (standing / walking / running), grey = outside the zone; foot point red = someone is inside this person's personal radius; a line under a box = legs hidden, feet estimated from the head; floor grid and zone outline; level banner | **2 · What the network sees**: the centre heatmap, with the detected peaks |
| **3 · Floor plan** from above, in metres: everyone with their personal-space circle (larger when walking) and walking direction | **4 · Crowd level**: the four metrics against their thresholds, the motion mix, a timeline and the processing speed |

Each clip is processed in two passes: first the pipeline itself runs over all frames and is timed (detector + floor
+ tracking + metrics, the speed shown in panel 4), then the dashboard is drawn and written to video. Drawing and video
encoding are slow and would distort the timing, so they are kept out of it.
"""))

cells.append(code(r"""PW, PH = 960, 540                       # panel size; the dashboard is 2 x 2 panels
FONT = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
FONT_B = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
_fonts = {}


_text_cache = {}


def text_patch(text, size, color, bold):
    # A text drawn once with PIL (OpenCV fonts have no ², ° or ·) as an alpha mask, plus its BGR colour. Cached,
    # because most dashboard texts repeat from frame to frame: this keeps the drawing fast enough for live video.
    key = (text, size, color, bold)
    if key not in _text_cache:
        if (size, bold) not in _fonts:
            _fonts[size, bold] = ImageFont.truetype(FONT_B if bold else FONT, size)
        font = _fonts[size, bold]
        _, _, x1, y1 = font.getbbox(text)
        im = Image.new("L", (max(1, x1), max(1, y1)), 0)
        ImageDraw.Draw(im).text((0, 0), text, font=font, fill=255)
        if len(_text_cache) > 3000:
            _text_cache.clear()
        _text_cache[key] = (np.asarray(im)[..., None], np.array(color[::-1], np.float32))
    return _text_cache[key]


def draw_texts(img_bgr, items):
    # items: (x, y, text, size, rgb, bold); (x, y) is the top left of the text. Draws in place and returns the image.
    H, W = img_bgr.shape[:2]
    for x, y, text, size, color, bold in items:
        alpha, col = text_patch(text, size, tuple(color), bold)
        x, y = int(x), int(y)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + alpha.shape[1], W), min(y + alpha.shape[0], H)
        if x1 > x0 and y1 > y0:
            a = alpha[y0 - y:y1 - y, x0 - x:x1 - x] * np.float32(1 / 255)
            roi = img_bgr[y0:y1, x0:x1]
            roi[:] = (roi * (1 - a) + col * a + 0.5).astype(np.uint8)
    return img_bgr


def panel_geometry(w, h):
    s = min(PW / w, PH / h)
    return s, (PW - round(w * s)) // 2, (PH - round(h * s)) // 2


def fit(img, geo):
    s, ox, oy = geo
    nw, nh = round(img.shape[1] * s), round(img.shape[0] * s)
    panel = np.full((PH, PW, 3), 18, np.uint8)
    panel[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return panel


def static_overlay(floor, zones, geo, step):
    # Floor grid (inside the zones) and zone outlines in panel pixels, drawn once per video (the camera is fixed).
    s, ox, oy = geo
    to_panel = lambda uv: (uv * s + [ox, oy]).round().astype(np.int32)
    grid, inside, outline = np.zeros((PH, PW, 3), np.uint8), np.zeros((PH, PW), np.uint8), np.zeros((PH, PW, 3), np.uint8)
    for zn in zones:
        (x0, z0), (x1, z1) = zn.polygon.min(0), zn.polygon.max(0)
        for x in np.arange(np.ceil(x0 / step) * step, x1, step):
            uv = floor.to_image(np.c_[np.full(80, x), np.linspace(z0, z1, 80)])
            cv2.polylines(grid, [to_panel(uv)], False, (0, 210, 255), 1, cv2.LINE_AA)
        for z in np.arange(np.ceil(z0 / step) * step, z1, step):
            uv = floor.to_image(np.c_[np.linspace(x0, x1, 80), np.full(80, z)])
            cv2.polylines(grid, [to_panel(uv)], False, (0, 210, 255), 1, cv2.LINE_AA)
        cv2.fillPoly(inside, [to_panel(zn.polygon_img)], 1)
        cv2.polylines(outline, [to_panel(zn.polygon_img)], True, (255, 255, 255), 2, cv2.LINE_AA)
    grid[inside == 0] = 0
    return grid, grid.any(2), outline, outline.any(2)


class PlanView:
    # Top view of the zones in metres, drawn into a PW x PH panel (camera at the bottom).

    def __init__(self, zones, step, margin=50):
        allp = np.concatenate([z.polygon for z in zones])
        (x0, z0), (x1, z1) = allp.min(0) - 1.0, allp.max(0) + 1.0
        self.s = min((PW - 2 * margin) / (x1 - x0), (PH - 2 * margin - 30) / (z1 - z0))
        self.cx, self.z0, self.margin = (x0 + x1) / 2, z0, margin
        self.base = np.full((PH, PW, 3), 24, np.uint8)
        for x in np.arange(np.ceil(x0 / step) * step, x1, step):
            cv2.line(self.base, self.pt([x, z0]), self.pt([x, z1]), (44, 44, 44), 1)
        for z in np.arange(np.ceil(z0 / step) * step, z1, step):
            cv2.line(self.base, self.pt([x0, z]), self.pt([x1, z]), (44, 44, 44), 1)
        for zn in zones:
            cv2.fillPoly(self.base, [self.px(zn.polygon)], (46, 46, 46))
            cv2.polylines(self.base, [self.px(zn.polygon)], True, (150, 150, 150), 1, cv2.LINE_AA)
        a, b = self.pt([x0 + 0.5, z0 + 0.4]), self.pt([x0 + 0.5 + step, z0 + 0.4])
        cv2.line(self.base, a, b, (220, 220, 220), 2)
        self.scale_text = (a[0], a[1] - 22, f"{step:g} m")

    def px(self, xz):
        xz = np.asarray(xz, float).reshape(-1, 2)
        return np.c_[PW / 2 + (xz[:, 0] - self.cx) * self.s, PH - self.margin - (xz[:, 1] - self.z0) * self.s
                     ].round().astype(np.int32)

    def pt(self, xz):
        u, v = self.px(xz)[0]
        return int(u), int(v)


METRIC_ROWS = [("density", "density · people per m²", lambda v: f"{v:.2f} /m²", lambda b: f"{b:g}"),
               ("local_density", "local density · densest spots, people per m²", lambda v: f"{v:.2f} /m²",
                lambda b: f"{b:g}"),
               ("proximity", "proximity · share of people inside someone's personal radius", lambda v: f"{v:.0%}",
                lambda b: f"{b:.0%}"),
               ("occupancy", "occupancy · personal space needed / zone area", lambda v: f"{v:.2f}", lambda b: f"{b:g}")]


def metric_bar(img, texts, x, y, w, label, value, bounds, fmt, fmt_bound):
    vmax = bounds[-1] * 1.3
    edges = [0.0, *bounds, vmax]
    for k in range(4):
        a, b = x + int(w * edges[k] / vmax), x + int(w * edges[k + 1] / vmax)
        cv2.rectangle(img, (a, y), (b, y + 14), tuple(int(c * 0.45) for c in hex2bgr(LEVEL_HEX[LEVELS[k]])), -1)
    lvl = LEVELS[level_of(value, bounds)]
    vx = x + int(w * min(value, vmax) / vmax)
    cv2.rectangle(img, (x, y), (vx, y + 14), hex2bgr(LEVEL_HEX[lvl]), -1)
    cv2.line(img, (vx, y - 4), (vx, y + 18), (255, 255, 255), 2)
    texts.append((x, y - 24, label, 16, (200, 200, 200), False))
    texts.append((x + w + 16, y - 7, fmt(value), 22, hex2rgb(LEVEL_HEX[lvl]), True))
    for bnd in bounds:
        texts.append((x + int(w * bnd / vmax) - 8, y + 16, fmt_bound(bnd), 11, (140, 140, 140), False))


def panel_detections(frame, people, geo, overlay=None, base=None):
    # Panel 1 without its texts: boxes coloured by motion (grey = outside the zone), foot points, floor grid, zone.
    # base: the frame already fitted to the panel (saves resizing it twice).
    s, ox, oy = geo
    p1 = fit(frame, geo) if base is None else base.copy()
    if overlay is not None:
        grid, gmask, outline, omask = overlay
        p1[gmask] = (0.5 * p1[gmask] + 0.5 * grid[gmask]).astype(np.uint8)
        p1[omask] = outline[omask]
    for p in people:
        x1, y1, x2, y2 = (p["box"] * s + [ox, oy, ox, oy]).round().astype(int)
        if not p["in_zone"]:
            cv2.rectangle(p1, (x1, y1), (x2, y2), hex2bgr(OUTSIDE_HEX), 1)
            continue
        cv2.rectangle(p1, (x1, y1), (x2, y2), hex2bgr(MOTION_HEX[p["motion"]]), 1 if p["motion"] == "standing" else 2)
        fx, fy = (p["feet"] * s + [ox, oy]).round().astype(int)
        if p["from_head"]:  # legs hidden: feet estimated from the head
            cv2.line(p1, ((x1 + x2) // 2, y2), (fx, fy), hex2bgr(MOTION_HEX[p["motion"]]), 1, cv2.LINE_AA)
        cv2.circle(p1, (fx, fy), 3, hex2bgr(CONFLICT_HEX) if p["conflict"] else (255, 255, 255), -1, cv2.LINE_AA)
    p1[:40] = (p1[:40] * 0.3).astype(np.uint8)
    return p1


def panel_heatmap(frame, det, geo, base=None):
    # Panel 2 without its texts: the centre heatmap over the darkened frame, with the detected peaks.
    s, ox, oy = geo
    p2 = ((fit(frame, geo) if base is None else base) * 0.3).astype(np.uint8)
    nw, nh = round(frame.shape[1] * s), round(frame.shape[0] * s)
    hm_p = cv2.resize(det["heatmap"].astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR).clip(0, 1)
    col = cv2.applyColorMap((hm_p * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = np.clip(hm_p * 1.6, 0, 1)[..., None]
    p2[oy:oy + nh, ox:ox + nw] = (p2[oy:oy + nh, ox:ox + nw] * (1 - a) + col * a).astype(np.uint8)
    for u, v in det["centres"] * s + [ox, oy]:
        cv2.circle(p2, (int(u), int(v)), 4, (255, 255, 0), 1, cv2.LINE_AA)
    p2[:40] = (p2[:40] * 0.3).astype(np.uint8)
    return p2


def draw_timeline(canvas, texts, hist, x, y, w, h):
    # People over time, with the level as a coloured stripe (no stripe where the level is None). hist holds lists
    # t, count, level and the visible window start, duration (seconds); label is optional.
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (36, 36, 36), -1)
    ts, start, span = np.asarray(hist["t"], float), hist.get("start", 0.0), max(hist["duration"], 1e-6)
    sel = np.flatnonzero(ts >= start)
    counts = np.asarray(hist["count"])[sel]
    if len(sel) > 1:
        xs = (x + (ts[sel] - start) / span * w).astype(int)
        levels, a = [hist["level"][i] for i in sel], 0
        for b in range(1, len(sel)):             # one stripe per run of frames with the same level
            if levels[b] != levels[a] or b == len(sel) - 1:
                if levels[a] is not None:
                    cv2.rectangle(canvas, (xs[a], y + h - 8), (xs[b], y + h), hex2bgr(LEVEL_HEX[levels[a]]), -1)
                a = b
        ys = (y + h - 10 - counts / max(10, counts.max() * 1.25) * (h - 14)).astype(int)
        cv2.polylines(canvas, [np.c_[xs, ys].astype(np.int32)], False, (240, 240, 240), 2, cv2.LINE_AA)
    texts.append((x, y - 22, f"{hist.get('label', 'people in the zone over time')} "
                  f"(max {counts.max() if len(counts) else 0}) · coloured stripe = level", 14, (170, 170, 170), False))


def render(frame, det, people, zones, zstate, geo, overlay, plan, hist, info, step):
    canvas = np.zeros((2 * PH, 2 * PW, 3), np.uint8)
    texts = []
    worst = max(zstate.values(), key=lambda m: LEVELS.index(m["level"]))

    # 1 · detections, motion, floor grid (top left)
    base = fit(frame, geo)
    p1 = panel_detections(frame, people, geo, overlay, base)
    cv2.rectangle(p1, (14, 50), (250, 96), hex2bgr(LEVEL_HEX[worst["level"]]), -1)
    texts.append((26, 54, worst["level"], 30, (20, 20, 20), True))
    cv2.rectangle(p1, (PW - 470, PH - 40), (PW - 10, PH - 10), (18, 18, 18), -1)
    for dx, (label, hx) in zip((0, 100, 195, 290), [(mo, MOTION_HEX[mo]) for mo in MOTIONS] + [("outside the zone", OUTSIDE_HEX)]):
        cv2.rectangle(p1, (PW - 460 + dx, PH - 31), (PW - 448 + dx, PH - 19), hex2bgr(hx), -1)
        texts.append((PW - 442 + dx, PH - 35, label, 15, (230, 230, 230), False))
    canvas[:PH, :PW] = p1

    # 2 · what the network sees: centre heatmap (top right)
    canvas[:PH, PW:] = panel_heatmap(frame, det, geo, base)
    texts.append((PW + 14, PH - 30, f"{len(det['boxes'])} peaks above the score threshold {THR:.2f} (cyan circles)",
                  15, (230, 230, 230), False))

    # 3 · floor plan, top view (bottom left)
    p3 = plan.base.copy()
    for p in people:
        if not p["in_zone"]:
            continue
        c = plan.pt(p["floor"])
        colour = hex2bgr(CONFLICT_HEX) if p["conflict"] else hex2bgr(MOTION_HEX[p["motion"]])
        cv2.circle(p3, c, max(2, round(p["radius"] * plan.s)), colour, 1, cv2.LINE_AA)
        if p["motion"] != "standing":
            cv2.arrowedLine(p3, c, plan.pt(p["floor"] + p["velocity"]), (235, 235, 235), 1, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(p3, c, 2, (255, 255, 255), -1, cv2.LINE_AA)
    canvas[PH:, :PW] = p3
    texts.append((plan.scale_text[0], PH + plan.scale_text[1], plan.scale_text[2], 15, (220, 220, 220), False))

    # 4 · crowd level (bottom right), drawn straight onto the canvas
    X, Y = PW, PH
    zn = max(zones, key=lambda z: LEVELS.index(zstate[z.name]["level"]))
    m = zstate[zn.name]
    cv2.rectangle(canvas, (X + 30, Y + 56), (X + 300, Y + 128), hex2bgr(LEVEL_HEX[m["level"]]), -1)
    texts += [(X + 44, Y + 64, m["level"], 40, (20, 20, 20), True),
              (X + 324, Y + 56, f"{m['count']} people in the zone ({zn.area:.0f} m²)", 24, (235, 235, 235), True),
              (X + 324, Y + 92, "   ".join(f"{k} {m['motions'][k]}" for k in MOTIONS), 17, (190, 190, 190), False),
              (X + 30, Y + 138, ("driven by " + " and ".join(m["drivers"])) if m["drivers"] else
               "all metrics are below their BUSY threshold", 16, (190, 190, 190), False)]
    rows = [r for r in METRIC_ROWS if r[0] in zn.cfg["levels"]]
    for k, (key, label, fmt, fmt_b) in enumerate(rows):
        metric_bar(canvas, texts, X + 40, Y + 200 + 53 * k, 620, label, m[key], zn.cfg["levels"][key], fmt, fmt_b)
    draw_timeline(canvas, texts, hist, X + 40, Y + 420, 880, 64)

    cv2.line(canvas, (PW, 0), (PW, 2 * PH), (70, 70, 70), 2)
    cv2.line(canvas, (0, PH), (2 * PW, PH), (70, 70, 70), 2)
    texts += [(14, 9, f"1 · Detections, motion, floor ({step:g} m grid)", 20, (255, 255, 255), True),
              (PW + 14, 9, "2 · What the network sees: centre heatmap", 20, (255, 255, 255), True),
              (14, PH + 9, "3 · Floor plan from above (camera at the bottom)", 20, (255, 255, 255), True),
              (PW + 14, PH + 9, "4 · Crowd level", 20, (255, 255, 255), True),
              (14, 2 * PH - 26, "circle = personal space (by motion) · red = someone inside it · arrow = 1 s of motion",
               14, (160, 160, 160), False),
              (PW + 14, 2 * PH - 48, info[0], 14, (160, 160, 160), False),
              (PW + 14, 2 * PH - 26, info[1], 14, (160, 160, 160), False)]
    return draw_texts(canvas, texts)
"""))

cells.append(md(r"""### Run the demo
Each clip is processed up to `MAX_SECONDS`. The dashboard videos, a CSV of the metrics per frame and two snapshots
(the middle of the clip and the highest level) are written to `OUT_DIR`.
"""))

cells.append(code(r"""def analyse(path, floor, zones, n):
    # Pass 1: the pipeline itself, timed per frame. Nothing is drawn or written here, so the time is the real cost.
    fps, W, H, _ = video_info(path)
    pipe = CrowdPipeline(floor, zones, H)
    states, t_det, t_pipe = [], [], []
    cap = cv2.VideoCapture(str(path))
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        t0 = time.perf_counter()
        det = detect(frame)
        t1 = time.perf_counter()
        people, zstate, worst = pipe.step(t, det)
        t2 = time.perf_counter()
        t_det.append(t1 - t0)
        t_pipe.append(t2 - t0)
        det["heatmap"] = det["heatmap"].astype(np.float16)  # kept for drawing; half the memory
        states.append({"t": t, "det": det, "people": people, "zstate": zstate, "worst": worst})
    cap.release()
    return states, 1000 * float(np.median(t_det)), 1 / float(np.median(t_pipe))


def footage_credit(path):
    # Credit line for the footer, from the file name: MOTChallenge preview clips and Pexels stock clips.
    name = path.stem.lower()
    if name.startswith("mot"):
        return " · footage © MOTChallenge (CC BY-NC-SA 3.0)"
    if name.startswith("pexels"):
        return " · footage: Pexels (Pexels licence)"
    return ""


def write_dashboard(path, states, floor, zones, info_speed, info_source):
    # Pass 2: draw the dashboard of every frame and write the videos and two snapshots.
    fps, W, H, _ = video_info(path)
    step = grid_step(zones)
    geo = panel_geometry(W, H)
    overlay, plan = static_overlay(floor, zones, geo, step), PlanView(zones, step)
    stem = out_dir / f"{path.stem}_demo"
    writers = [cv2.VideoWriter(str(stem.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * PW, 2 * PH))]
    if WRITE_WEBM:
        writers.append(cv2.VideoWriter(str(stem.with_suffix(".webm")), cv2.VideoWriter_fourcc(*"VP80"), fps, (2 * PW, 2 * PH)))
    assert all(w.isOpened() for w in writers), "cannot open the video writers"
    hist = {"t": [], "count": [], "level": [], "duration": len(states) / fps}
    peak_key, peak = None, None
    cap = cv2.VideoCapture(str(path))
    for i, st in enumerate(states):
        ok, frame = cap.read()
        assert ok, f"cannot read frame {i} of {path}"
        hist["t"].append(st["t"])
        hist["count"].append(st["worst"]["count"])
        hist["level"].append(st["worst"]["level"])
        info = (info_speed, f"{info_source} · t = {st['t']:4.1f} s{footage_credit(path)}")
        dash = render(frame, st["det"], st["people"], zones, st["zstate"], geo, overlay, plan, hist, info, step)
        for w in writers:
            w.write(dash)
        if i == len(states) // 2:
            cv2.imwrite(str(out_dir / f"{path.stem}_middle.png"), dash)
        key = (LEVELS.index(st["worst"]["level"]), st["worst"]["count"])
        if i >= fps and (peak_key is None or key > peak_key):  # after the first second (smoothing warms up)
            peak_key, peak = key, dash
    cap.release()
    for w in writers:
        w.release()
    if peak is not None:
        cv2.imwrite(str(out_dir / f"{path.stem}_peak.png"), peak)


def run_pipeline(path):
    # Pass 1 for one clip: floor, then the timed pipeline over MAX_SECONDS of video (GPU).
    fps, W, H, n_total = video_info(path)
    n = min(n_total, int(MAX_SECONDS * fps))
    floor, zones, floor_info = setup_floor(path)
    print(f"{path.stem}: {W}x{H} @ {fps:g} fps, {n} frames · {floor_info} · zone {sum(z.area for z in zones):.0f} m²")
    states, det_ms, pipe_fps = analyse(path, floor, zones, n)
    return {"floor": floor, "zones": zones, "states": states, "det_ms": det_ms, "pipe_fps": pipe_fps}


def make_outputs(path, floor, zones, states, det_ms, pipe_fps):
    # Pass 2 for one clip: dashboard video, snapshots, per-frame CSV and a summary row (CPU only).
    info_speed = (f"on this computer: detector {det_ms:.1f} ms per frame · whole pipeline {pipe_fps:.0f} frames/s "
                  f"(without drawing)")
    info_source = (f"run {run_name} · input {SIZE} px · "
                   f"{'calibrated camera' if path.stem in CAMERAS else 'floor estimated from the people'}")
    write_dashboard(path, states, floor, zones, info_speed, info_source)
    df = pd.DataFrame([{"t": st["t"], "detected": len(st["det"]["boxes"]), "count": st["worst"]["count"],
                        "density": st["worst"]["density"], "local_density": st["worst"]["local_density"],
                        "proximity": st["worst"]["proximity"],
                        "occupancy": st["worst"]["occupancy"], "level": st["worst"]["level"],
                        "driven_by": " and ".join(st["worst"]["drivers"]),
                        **{f"n_{k}": st["worst"]["motions"][k] for k in MOTIONS}} for st in states])
    df.to_csv(out_dir / f"{path.stem}_demo.csv", index=False)
    moving = (df.n_walking.sum() + df.n_running.sum()) / max(df["count"].sum(), 1)
    summary = {"clip": path.stem, "frames": len(df), "people (mean)": df["count"].mean(), "people (max)": df["count"].max(),
               "zone m²": sum(z.area for z in zones), "density /m²": df.density.mean(),
               "local density /m²": df.local_density.mean(), "proximity": df.proximity.mean(),
               "occupancy": df.occupancy.mean(), "moving share": moving,
               **{f"% time {l}": 100 * (df.level == l).mean() for l in LEVELS},
               "level driven by": df.driven_by[df.driven_by != ""].value_counts().idxmax() if (df.driven_by != "").any()
               else "-", "detector ms": det_ms, "pipeline frames/s": pipe_fps}
    return df, summary


# All GPU work first (pass 1 for every clip), then the slow drawing and video writing (pass 2), so the GPU is not
# left idle between clips.
t_start = time.time()
analysed = {Path(v).stem: run_pipeline(root / v) for v in VIDEOS}
results, summaries = {}, []
for v in VIDEOS:
    df, s = make_outputs(root / v, **analysed[Path(v).stem])
    results[Path(v).stem] = df
    summaries.append(s)
del analysed
summary_table = pd.DataFrame(summaries).set_index("clip")
summary_table.to_csv(out_dir / "demo_summary.csv")
print(f"done in {(time.time() - t_start) / 60:.1f} min")
display(summary_table.round(3))
"""))

cells.append(md(r"""### Results
The level over time for each clip, then the dashboard at the moment with the highest level of each clip.
"""))

cells.append(code(r"""from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

level_cmap = ListedColormap([LEVEL_HEX[l] for l in LEVELS])
fig, axes = plt.subplots(len(results), 1, figsize=(16, 2.4 * len(results)), squeeze=False)
for ax, (name, df) in zip(axes[:, 0], results.items()):
    top = df["count"].max() * 1.15 + 1
    codes = df.level.map(LEVELS.index).to_numpy()[None, :]       # level of each frame as one background strip
    ax.imshow(codes, cmap=level_cmap, vmin=-0.5, vmax=3.5, alpha=0.35, aspect="auto", interpolation="nearest",
              extent=(0, df.t.max(), 0, top), origin="lower")
    ax.plot(df.t, df["count"], color="k", lw=1.2)
    ax.plot(df.t, df.n_walking + df.n_running, color="#4361ee", lw=1)
    ax.set(ylabel="people", xlim=(0, df.t.max()), ylim=(0, top), title=f"{name}: level over time")
    handles = [Patch(color=LEVEL_HEX[l], alpha=0.35, label=l) for l in LEVELS if (df.level == l).any()]
    handles += [Line2D([], [], color="k", lw=1.2, label="people in the zone"),
                Line2D([], [], color="#4361ee", lw=1, label="of whom moving (measured after 0.7 s of tracking)")]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=6)
axes[-1, 0].set_xlabel("time (s)")
fig.tight_layout()
plt.show()

for name in results:
    snap = out_dir / f"{name}_peak.png"
    if snap.exists():
        fig, ax = plt.subplots(figsize=(16, 9))
        ax.imshow(cv2.cvtColor(cv2.imread(str(snap)), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{name}: the moment with the highest level")
        ax.axis("off")
        fig.tight_layout()
        plt.show()

print("dashboard videos:")
for name in results:
    for ext in (".mp4", ".webm"):
        f = out_dir / f"{name}_demo{ext}"
        if f.exists():
            print(f"  {f.relative_to(root) if f.is_relative_to(root) else f}  ({f.stat().st_size / 1e6:.1f} MB)")
"""))

cells.append(md(r"""## Talking points for the demo
- **The model** has 2.4 M parameters and was trained from scratch on COCO photos. It does not slide boxes over the
  image: it marks each person's **centre** on a heatmap and predicts the **four distances** to the box sides there
  (Part 1). A 3×3 max-pool turns heatmap peaks into people, so no box-overlap NMS is needed.
- **It works on footage it never saw**: surveillance video from MOTChallenge, at the speed shown in panel 4.
- **A head count is not a crowd level.** The floor mapping turns pixels into metres, so the same number of people
  means something different on a wide street than in a narrow passage; and people who **walk** need more room than
  people who stand, which raises proximity and occupancy.
- **Limits**: the tracker is a simple placeholder (the project's Kalman + Hungarian tracker replaces it); without a
  calibrated camera the floor is estimated from the people (average height, assumed field of view), so distances are
  approximate; the detector misses people who are mostly hidden in dense crowds, so counts there are too low. With
  a calibrated camera YAML (`configs/cameras/`, listed in `CAMERAS`), the same notebook uses measured distances and
  hand-drawn zones.
"""))

nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
for k, c in enumerate(nb.cells):
    c["id"] = f"demo-{k:03d}"
nbformat.validate(nb)
nbformat.write(nb, OUT)
print(f"wrote {OUT.relative_to(ROOT)}: {len(nb.cells)} cells")
