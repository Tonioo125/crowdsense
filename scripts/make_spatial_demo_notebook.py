"""Create notebooks/04_spatial_demo.ipynb. Usage: python scripts/make_spatial_demo_notebook.py notebooks/04_spatial_demo.ipynb"""
import sys

import nbformat

out = sys.argv[1]
md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell
cells = []

cells.append(md(r"""# 04 · Space, not head count: same crowd size, different danger

CrowdSense judges a crowd by **how much room people have**, not by how many there are. Twenty people spread over a
plaza are fine; twenty people packed into a corridor are not. This notebook shows that on real photos: images with a
**similar number of detected people** end up at **different crowd levels**, because the floor area they occupy and
the distances between them differ.

**Pipeline per image**
1. **Detect** people with the trained detector (`detector.torchscript.pt`, from notebook 02) and drop second boxes
   on the same person, as the pipeline does (`remove_second_boxes` in `configs/settings.yaml`).
2. **Calibrate the camera from the people themselves.** The COCO photos come without a camera calibration, so it is
   estimated from the detections. Standing people are about `PERSON_HEIGHT_M` tall, and on a flat floor a person
   looks taller the lower their feet are in the image. That relation gives the **horizon** and the **camera height**,
   and with an assumed field of view (`HFOV_DEG`) a full **ground-plane homography** (image pixels → metres on the
   floor), in the spirit of Hoiem, Efros & Hebert, *Putting Objects in Perspective* (CVPR 2006). In the real
   pipeline this step is replaced by the measured calibration in `configs/cameras/*.yaml`.
3. **Map each person's foot point to the floor** and measure, in metres:
   - **density**: people per m² of the visible floor (the zone);
   - **local density**: people per m² around each person (Gaussian kernel, `local_density.radius`), at the densest
     spots (`local_density.quantile` over the people), so a packed group inside a large zone still shows;
   - **proximity**: share of people inside someone else's personal radius, counted only where the local density
     reaches `proximity_min_local_density`;
   - **occupancy**: personal space needed ÷ floor available.
4. **Level** (OK / BUSY / CROWDED / CRITICAL) = the worst level of the four, with the thresholds from
   `configs/settings.yaml`. Photos have no motion, so everyone counts as *standing* (the most lenient case).

The metrics are computed by `crowdsense.metrics.compute_metrics`, the same code the pipeline, the demo and the MOT20
evaluation use. The camera calibration below is specific to single photos.

**Assumptions to keep in mind:** a flat floor, an upright camera (no roll), people of average height, and an assumed
field of view. Section 4 shows how sensitive the result is to the last two. The *visible floor* includes floor that
is hidden behind people or not walkable; a real deployment draws its zones by hand.
"""))

cells.append(code(r"""RUN_NAME = "baseline"          # detector run in runs/detector/
RUNS_DIR = "runs/detector"
DATA_DIR = "data/coco_persons"
OUT_DIR = "runs/analysis"
SETTINGS = "configs/settings.yaml"
IMAGES_DIR = ""                # optional: a folder of your own photos (e.g. expo or park scenes), analysed in section 5
DEVICE = "cuda"

PERSON_HEIGHT_M = 1.70         # average height of a standing person
HFOV_DEG = 60.0                # assumed horizontal field of view (typical phone or CCTV camera: 50-70°)
MIN_ASPECT = 1.8               # boxes at least this tall/wide count as standing people for the calibration
MIN_CALIB_PEOPLE = 6           # fewer standing people: the image is skipped
MAX_CALIB_ERROR = 0.12         # median relative head-position error allowed for a calibration
CAMERA_HEIGHT_RANGE = (0.8, 30.0)  # plausible camera heights (m); outside: the fit is rejected
HORIZON_MARGIN = 0.06          # feet closer than this share of the image height to the horizon are not used:
                               # there, a pixel of error is metres of distance
MAX_DEPTH_M = 40.0             # the zone never reaches further than this from the camera
AREA_RANGE = (10.0, 3000.0)    # zones outside this size (m²) are treated as calibration failures
COUNT_BAND = (10, 30)          # compare images whose detected count lies in this range
N_SHOW = 3                     # matched pairs shown
GRID_M = 2.0                   # spacing of the floor grid drawn into the photos (m)
""", metadata={"tags": ["parameters"]}))

cells.append(code(r"""import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.patches import Circle, Polygon
from scipy.optimize import least_squares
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
sys.path.insert(0, str(root / "src"))
from crowdsense.metrics import Settings, compute_metrics  # noqa: E402  the pipeline's metrics

run_dir, data_dir = root / RUNS_DIR / RUN_NAME, root / DATA_DIR
out_dir = root / OUT_DIR
out_dir.mkdir(parents=True, exist_ok=True)
dev = torch.device(DEVICE if DEVICE != "cuda" or torch.cuda.is_available() else "cpu")
settings = yaml.safe_load((root / SETTINGS).read_text())
LEVELS = ["OK", "BUSY", "CROWDED", "CRITICAL"]
LEVEL_COLORS = {"OK": "#2a9d8f", "BUSY": "#e9c46a", "CROWDED": "#f4a261", "CRITICAL": "#e63946"}
print(f"detector: {run_dir}\nthresholds: {settings['levels']}, standing space: {settings['personal_space']['standing']}")
"""))

cells.append(md(r"""## 1. Detector
The same `detect(frame)` as in notebook 03: letterbox to the recommended input size, run the TorchScript model, keep
the detections above the model card's score threshold. Then, as in the pipeline, a box lying inside a stronger box
that starts at the same head and is about as wide is dropped: in groups the detector sometimes boxes one person twice
(the whole body and the upper body), which would count them twice and put them half a metre from themselves. The foot
point of a person is the bottom centre of the box.
"""))

cells.append(code(r"""card = json.loads((run_dir / "model_card.json").read_text())
detector = torch.jit.load(str(run_dir / card["files"]["torchscript"]), map_location=dev).eval()


@torch.no_grad()
def detect(frame_bgr, size=None, score_thr=None):
    size = size or card["input"]["recommended_size"]
    score_thr = card["score_threshold"] if score_thr is None else score_thr
    h, w = frame_bgr.shape[:2]
    s = size / max(h, w)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:round(h * s), :round(w * s)] = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                                                      (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR)
    boxes, scores = detector(torch.from_numpy(canvas).permute(2, 0, 1)[None].to(dev))
    keep = scores[0] >= score_thr
    boxes = (boxes[0][keep] / s).cpu().numpy()
    scores = scores[0][keep].cpu().numpy()
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, w)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, h)
    if settings.get("remove_second_boxes", True):
        keep = remove_second_boxes(boxes, scores)
        boxes, scores = boxes[keep], scores[keep]
    return boxes, scores


def remove_second_boxes(b, scores, overlap=0.8, top=0.15, width=0.5):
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


def foot_points(boxes):
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)


print(f"run {RUN_NAME}: best epoch {card['best_epoch']}, input {card['input']['recommended_size']}, "
      f"score threshold {card['score_threshold']:.3f}")
"""))

cells.append(md(r"""## 2. Ground plane from the people in the image
Camera model: a pinhole camera at height `h` above a flat floor, pitched down by `θ`, no roll, principal point at
the image centre, focal length from `HFOV_DEG`. A floor point `(X, Z)` (metres; `X` sideways, `Z` forwards) maps to
the image by the homography `G = K · [e₁ | (0, −sin θ, cos θ)ᵀ | (0, h cos θ, h sin θ)ᵀ]`, and `G⁻¹` maps foot
points back to the floor.

**Fitting `θ` and `h`.** For each detected standing person (tall, narrow box whose head and feet are both inside the
image), put a `PERSON_HEIGHT_M`-tall person at its foot point and project the head. Then choose `θ` and `h` so the
projected heads land on the tops of the boxes. A linear fit of box height against foot row (people look taller lower
in the image) gives the starting point; a robust least-squares fit (soft-L1) refines it so that children, sitting
people and bad boxes do not dominate. An image is used only if the median head error is below `MAX_CALIB_ERROR` of
the person's height.
"""))

cells.append(code(r"""class GroundCamera:
    # Pinhole camera over a flat floor: image pixels <-> floor metres.

    def __init__(self, img_w, img_h, pitch, height, hfov_deg=HFOV_DEG):
        self.f = (img_w / 2) / np.tan(np.radians(hfov_deg) / 2)
        self.cx, self.cy, self.pitch, self.height = img_w / 2, img_h / 2, pitch, height
        s, c = np.sin(pitch), np.cos(pitch)
        K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])
        self.G = K @ np.array([[1, 0, 0], [0, -s, height * c], [0, c, height * s]])  # floor (X, Z, 1) -> image
        self.G_inv = np.linalg.inv(self.G)

    @property
    def horizon(self):
        return self.cy - self.f * np.tan(self.pitch)

    def to_floor(self, uv):
        p = np.c_[uv, np.ones(len(uv))] @ self.G_inv.T
        return p[:, :2] / p[:, 2:3]

    def to_image(self, xz, y=0.0):
        # Project floor points (X, Z), lifted to height y (metres), into the image.
        s, c = np.sin(self.pitch), np.cos(self.pitch)
        X, Z = xz[:, 0], xz[:, 1]
        py, pz = (self.height - y) * c - Z * s, (self.height - y) * s + Z * c
        return np.c_[self.cx + self.f * X / pz, self.cy + self.f * py / pz]


def standing_people(boxes, img_w, img_h):
    bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    return (bh / np.maximum(bw, 1) >= MIN_ASPECT) & (boxes[:, 1] > 3) & (boxes[:, 3] < img_h - 3) & (bh >= 12)


def calibrate(boxes, img_w, img_h, person_h=PERSON_HEIGHT_M, hfov_deg=HFOV_DEG):
    # Fit camera pitch and height to the detected people. Returns (camera, median relative error) or (None, reason).
    ok = standing_people(boxes, img_w, img_h)
    if ok.sum() < MIN_CALIB_PEOPLE:
        return None, "too few standing people"
    b = boxes[ok]
    feet, top, bh = foot_points(b), b[:, 1], b[:, 3] - b[:, 1]
    a, c = np.polyfit(feet[:, 1], bh, 1)  # box height = a * foot row + c
    if a <= 0:
        return None, "people do not get taller towards the camera"
    f = (img_w / 2) / np.tan(np.radians(hfov_deg) / 2)
    pitch0 = float(np.clip(np.arctan2(img_h / 2 - (-c / a), f), -0.15, 1.3))
    height0 = float(np.clip(person_h / a, 0.5, 80))

    def residuals(p):
        cam = GroundCamera(img_w, img_h, p[0], np.exp(p[1]), hfov_deg)
        head = cam.to_image(cam.to_floor(feet), y=person_h)
        return (head[:, 1] - top) / bh

    sol = least_squares(residuals, [pitch0, np.log(height0)], loss="soft_l1", f_scale=0.1,
                        bounds=([-0.2, np.log(0.3)], [1.4, np.log(100.0)]))
    cam = GroundCamera(img_w, img_h, sol.x[0], float(np.exp(sol.x[1])), hfov_deg)
    err = float(np.median(np.abs(residuals(sol.x))))
    if err > MAX_CALIB_ERROR:
        return None, f"poor fit (median head error {err:.2f})"
    if not CAMERA_HEIGHT_RANGE[0] <= cam.height <= CAMERA_HEIGHT_RANGE[1]:
        return None, f"implausible camera height ({cam.height:.1f} m)"
    if np.median(feet[:, 1]) < cam.horizon + HORIZON_MARGIN * img_h:
        return None, "people too close to the horizon"
    return cam, err
"""))

cells.append(md(r"""## 3. Crowd metrics on the floor
**Zone = the visible floor** from the bottom of the image up to a little beyond most of the people (the 90th
percentile of their distance, at most `MAX_DEPTH_M`), mapped to the floor. People beyond it (orange crosses in the
figures) are outside the zone, just as with a hand-drawn zone. Feet close to the horizon are not used: there, one
pixel of error is metres of distance. Because a homography maps straight lines to straight lines, this is a
quadrilateral, and its area follows from the shoelace formula. The metrics and the level come from
`crowdsense.metrics.compute_metrics` with `configs/settings.yaml`; everyone is *standing*.
"""))

cells.append(code(r"""STAND = settings["personal_space"]["standing"]
METRIC_SETTINGS = Settings(settings)


def shoelace(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def level_of(value, bounds):
    return int(sum(value >= b for b in bounds))


def crowd_metrics(points, area):
    # The pipeline's metrics (crowdsense.metrics) for standing people, plus the nearest-neighbour distance for display.
    n = len(points)
    m = compute_metrics("image", area, points, ["standing"] * n, METRIC_SETTINGS)
    nn = cKDTree(points).query(points, k=2)[0][:, 1] if n >= 2 else np.full(n, np.inf)
    return {"count": n, "area_m2": area, "density": m.density, "local_density": m.local_density,
            "proximity": m.proximity, "occupancy": m.occupancy, "conflict": m.conflict,
            "nn_median_m": float(np.median(nn)) if n >= 2 else np.nan, "level": m.level.name, "drivers": m.drivers}


def analyse(frame_bgr, hfov_deg=HFOV_DEG, person_h=PERSON_HEIGHT_M, boxes=None):
    # Detect, calibrate, map to the floor, compute the metrics. Returns a dict, or None if calibration fails.
    h, w = frame_bgr.shape[:2]
    if boxes is None:
        boxes, _ = detect(frame_bgr)
    cam, err = calibrate(boxes, w, h, person_h, hfov_deg)
    if cam is None:
        return {"boxes": boxes, "error": err}
    feet = foot_points(boxes)
    usable = feet[:, 1] > cam.horizon + HORIZON_MARGIN * h  # near the horizon, depth is unreliable
    floor = cam.to_floor(feet[usable])
    # Zone: the visible floor from the bottom of the image to a little beyond most of the people (90th percentile
    # of their distance, so one far-away detection does not stretch it), at most MAX_DEPTH_M.
    v_limit = cam.horizon + HORIZON_MARGIN * h
    z_limit = cam.to_floor(np.array([[w / 2, v_limit]]))[0, 1]
    z_far = min(1.15 * np.quantile(floor[:, 1], 0.9) + 1.0, MAX_DEPTH_M, z_limit)
    v_far = float(np.clip(cam.to_image(np.array([[0.0, z_far]]))[0, 1], v_limit, h - 1))
    zone_img = np.array([[0, v_far], [w, v_far], [w, h], [0, h]], float)
    zone = cam.to_floor(zone_img)
    inside = feet[:, 1] >= v_far  # people in the zone (the zone spans the full image width)
    area = shoelace(zone)
    if not AREA_RANGE[0] <= area <= AREA_RANGE[1]:
        return {"boxes": boxes, "error": f"implausible zone ({area:.0f} m²)"}
    floor = cam.to_floor(feet[inside])
    m = crowd_metrics(floor, area)
    return {**m, "boxes": boxes, "feet": feet[inside], "outside": feet[~inside], "floor": floor, "zone": zone,
            "zone_img": zone_img, "camera": cam, "calib_error": err, "camera_height_m": cam.height,
            "pitch_deg": np.degrees(cam.pitch)}
"""))

cells.append(md(r"""## 4. Many people, but is it crowded?
Every image of minival and test is analysed (the detector never trained on them). Each dot below is one image that
could be calibrated: **head count** on the x-axis, **density** on the y-axis, coloured by level. If the head count
alone decided the danger, the colours would change from left to right. They change from **bottom to top** instead:
at the same count, an image can be OK or CRITICAL depending on the space the people have.
"""))

cells.append(code(r"""recs = [r for split in ("minival", "test")
        for r in json.loads((data_dir / "annotations" / f"{split}.json").read_text())["images"]]
rows, results, skipped = [], {}, {}
t0 = time.time()
for r in recs:
    img = cv2.imread(str(data_dir / r["file"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    res = analyse(img)
    if "error" in res:
        skipped[res["error"].split(" (")[0]] = skipped.get(res["error"].split(" (")[0], 0) + 1
        continue
    results[r["file"]] = res
    rows.append({"file": r["file"], "annotated": len(r["boxes"]), "crowd_region": bool(r["ignore"]),
                 **{k: res[k] for k in ("count", "area_m2", "density", "local_density", "proximity", "occupancy", "nn_median_m",
                                        "level", "camera_height_m", "pitch_deg", "calib_error")}})
table = pd.DataFrame(rows)
table.to_csv(out_dir / f"{RUN_NAME}_spatial_metrics.csv", index=False)
print(f"{len(recs)} images in {time.time() - t0:.0f} s: {len(table)} calibrated, skipped: {skipped}")
print("levels of the calibrated images:", table.level.value_counts().reindex(LEVELS, fill_value=0).to_dict())

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for lvl in LEVELS:
    t = table[table.level == lvl]
    axes[0].scatter(t["count"], t.density, s=12, alpha=0.7, color=LEVEL_COLORS[lvl], label=f"{lvl} ({len(t)})")
for b, name in zip(settings["levels"]["density"], LEVELS[1:]):
    axes[0].axhline(b, color=LEVEL_COLORS[name], ls=":", lw=1)
axes[0].axvspan(*COUNT_BAND, color="grey", alpha=0.08, label=f"compared below: {COUNT_BAND[0]}-{COUNT_BAND[1]} people")
axes[0].set(xlabel="detected people", ylabel="people per m² of visible floor", yscale="log",
            title="Same head count, very different density")
axes[0].legend(fontsize=8)
band = table[table["count"].between(*COUNT_BAND)]
share = band.groupby("level").size().reindex(LEVELS, fill_value=0) / max(len(band), 1)
axes[1].bar(LEVELS, share.values, color=[LEVEL_COLORS[l] for l in LEVELS])
for i, v in enumerate(share.values):
    axes[1].text(i, v + 0.01, f"{v:.0%}", ha="center")
axes[1].set(ylabel="share of images", ylim=(0, 1),
            title=f"Levels of the {len(band)} images with {COUNT_BAND[0]}-{COUNT_BAND[1]} detected people")
fig.tight_layout()
fig.savefig(out_dir / f"{RUN_NAME}_spatial_scatter.png", dpi=100)
plt.show()
corr = np.corrcoef(np.log(band["count"]), np.log(band.density))[0, 1] if len(band) > 2 else np.nan
print(f"within the band, correlation of log(count) and log(density): {corr:.2f} (0 = the count says nothing about density)")
"""))

cells.append(md(r"""### 4.1 Side by side: the same number of people, open versus tight
Each row pairs a **CROWDED/CRITICAL** image with an **OK** image that has (almost) the same number of detected
people. For each image, left: the photo with the detections (green), foot points (cyan), people beyond the zone
(orange crosses), the zone (white dashed), the estimated horizon (blue) and a **2 m floor grid** projected through
the estimated homography (yellow). If the grid looks like a believable floor, the geometry is right. Right: the same
people seen from above, in metres, each with a circle of their personal radius (0.5 m standing); red circles mark
the people counted by proximity (someone inside their radius, where the local density reaches
`proximity_min_local_density`). (Zones of open scenes often reach the `MAX_DEPTH_M` limit,
which is why their areas are similar.)
"""))

cells.append(code(r"""def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION), cv2.COLOR_BGR2RGB)


def draw_floor_grid(ax, res, step=GRID_M):
    cam, zone = res["camera"], res["zone"]
    z0, z1, x_half = zone[:, 1].min(), zone[:, 1].max(), np.abs(zone[:, 0]).max()
    for x in np.arange(-np.ceil(x_half / step) * step, x_half + 1e-6, step):
        zs = np.linspace(z0, z1, 60)
        uv = cam.to_image(np.c_[np.full_like(zs, x), zs])
        ax.plot(uv[:, 0], uv[:, 1], color="yellow", lw=0.6, alpha=0.55)
    for z in np.arange(np.ceil(z0 / step) * step, z1 + 1e-6, step):
        xs = np.linspace(-x_half, x_half, 60)
        uv = cam.to_image(np.c_[xs, np.full_like(xs, z)])
        ax.plot(uv[:, 0], uv[:, 1], color="yellow", lw=0.6, alpha=0.55)


def show(rgb, res, ax_img, ax_top, title):
    ax_img.imshow(rgb)
    draw_floor_grid(ax_img, res)
    for x1, y1, x2, y2 in res["boxes"]:
        ax_img.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=0.8))
    ax_img.plot(res["feet"][:, 0], res["feet"][:, 1], "o", color="cyan", ms=2.5)
    if len(res["outside"]):
        ax_img.plot(res["outside"][:, 0], res["outside"][:, 1], "x", color="orange", ms=4)
    ax_img.add_patch(Polygon(res["zone_img"], closed=True, fill=False, ec="white", ls="--", lw=1))
    ax_img.axhline(res["camera"].horizon, color="#4ea8de", lw=1.2)
    ax_img.set_xlim(0, rgb.shape[1])
    ax_img.set_ylim(rgb.shape[0], 0)
    ax_img.set_title(title, fontsize=10, color=LEVEL_COLORS[res["level"]], fontweight="bold")
    ax_img.axis("off")
    pts = res["floor"]
    ax_top.add_patch(Polygon(res["zone"], closed=True, fc="#f1f1f1", ec="grey", ls="--"))
    for (x, z), hit in zip(pts, res["conflict"]):
        ax_top.add_patch(Circle((x, z), STAND["radius"], fc="none", ec="#e63946" if hit else "#2a9d8f"))
    ax_top.plot(pts[:, 0], pts[:, 1], "k.", ms=3)
    ax_top.set_aspect("equal")
    ax_top.autoscale_view()
    ax_top.set(xlabel="X (m)", ylabel="distance from camera Z (m)")
    ax_top.set_title(f"{res['count']} people · {res['area_m2']:.0f} m² · {res['density']:.2f}/m² · "
                     f"local {res['local_density']:.1f}/m² · occupancy {res['occupancy']:.2f}\n"
                     f"nearest neighbour median {res['nn_median_m']:.2f} m · proximity {res['proximity']:.0%}",
                     fontsize=9)


def level_title(res):
    return f"{res['level']}  ({res['count']} people)" + (f", driven by {', '.join(res['drivers'])}" if res["drivers"] else "")


# Pair every crowded image with an OK image of (almost) the same head count.
band = table[table["count"].between(*COUNT_BAND)]
tight_pool = band[band.level.isin(["CROWDED", "CRITICAL"])]
if len(tight_pool) < N_SHOW:
    tight_pool = band[band.level != "OK"]
tight_pool = tight_pool.assign(rank=tight_pool.level.map(LEVELS.index)).sort_values(["rank", "occupancy"], ascending=False)
# Open candidates exclude images with COCO crowd regions: there the annotators saw a crowd too dense to label,
# so a low count would only mean the detector missed people (e.g. a packed beach with people under umbrellas).
open_pool, pairs = band[(band.level == "OK") & ~band.crowd_region], []
for _, t in tight_pool.iterrows():
    if len(pairs) == N_SHOW or open_pool.empty:
        break
    cand = open_pool.assign(gap=(open_pool["count"] - t["count"]).abs()).sort_values(["gap", "occupancy"])
    if cand.iloc[0].gap <= 2:
        pairs.append((cand.iloc[0], t))
        open_pool = open_pool.drop(cand.index[0])
assert pairs, "no matching pairs: widen COUNT_BAND"

fig, axes = plt.subplots(len(pairs), 4, figsize=(27, 5.4 * len(pairs)), squeeze=False,
                         gridspec_kw={"width_ratios": [1.4, 1, 1.4, 1]})
for row_axes, (o, t) in zip(axes, pairs):
    for (ax_img, ax_top), r in ((row_axes[:2], o), (row_axes[2:], t)):
        show(read_rgb(data_dir / r.file), results[r.file], ax_img, ax_top, level_title(results[r.file]))
fig.suptitle("Same number of people, different space: open (left) versus tight (right)", fontsize=15)
fig.tight_layout()
fig.savefig(out_dir / f"{RUN_NAME}_spatial_pairs.png", dpi=80)
plt.show()

groups = {"Open spaces": pd.DataFrame([o for o, _ in pairs]), "Tight spaces": pd.DataFrame([t for _, t in pairs])}
display(pd.concat(groups)[["file", "count", "area_m2", "density", "local_density", "nn_median_m", "proximity",
                           "occupancy", "level"]].round(2))
"""))

cells.append(md(r"""### 4.2 How much do the assumptions matter?
The field of view and the average person height are assumed, not measured. Below, the images shown above are
re-analysed with other plausible values (same detections). The distances and areas change, but if the **open** images
stay at the low levels and the **tight** images at the high levels, the conclusion does not depend on the exact
assumptions.
"""))

cells.append(code(r"""variants = [(HFOV_DEG, PERSON_HEIGHT_M), (50.0, PERSON_HEIGHT_M), (70.0, PERSON_HEIGHT_M),
            (HFOV_DEG, 1.60), (HFOV_DEG, 1.80)]
sens = {}
for name, sel in groups.items():
    for _, row in sel.iterrows():
        img = cv2.imread(str(data_dir / row.file), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        boxes = results[row.file]["boxes"]
        for fov, ph in variants:
            res = analyse(img, hfov_deg=fov, person_h=ph, boxes=boxes)
            sens[(name, Path(row.file).name), f"FOV {fov:g}°, {ph:.2f} m"] = (
                "fit failed" if "error" in res else f"{res['level']} ({res['density']:.2f}/m²)")
sens_table = pd.Series(sens).unstack()[[f"FOV {f:g}°, {h:.2f} m" for f, h in variants]]
display(sens_table)
"""))

cells.append(md(r"""### 4.3 What the detector sees: learned features
The detector was trained from scratch, so everything it knows about people it learned from the data. Below:
- **First-layer filters** (the 3×3 RGB kernels of the stem convolution). Learned filters typically turn out to be
  edge, line and colour-contrast detectors: the same building blocks that traditional computer vision designs by
  hand (Sobel, Prewitt, Gabor filters), but learned instead of chosen.
- **Feature maps** at increasing depth, shown as the mean activation strength over all channels: the early stage
  responds to edges and texture everywhere, the deeper stages to body parts and then to whole people in context.
- **Centre heatmap**: the network's output. Every peak is one person's centre; this is what the counts and the
  foot points come from.
"""))

cells.append(code(r"""net = detector.net
stem_w = next(p for p in net.stem.parameters() if p.dim() == 4).detach().float().cpu().numpy()  # (C, 3, k, k)
order = np.argsort(-np.abs(stem_w).reshape(len(stem_w), -1).sum(1))  # strongest filters first
n_f = min(32, len(stem_w))
fig, axes = plt.subplots(2, n_f // 2, figsize=(n_f * 0.6, 2.8))
for ax, k in zip(axes.flat, order[:n_f]):
    w = stem_w[k].transpose(1, 2, 0)
    ax.imshow((w - w.min()) / (w.max() - w.min() + 1e-9), interpolation="nearest")
    ax.axis("off")
fig.suptitle(f"The {n_f} strongest first-layer filters (of {len(stem_w)}), {stem_w.shape[2]}x{stem_w.shape[3]} RGB, learned from scratch")
fig.tight_layout()
plt.show()


@torch.no_grad()
def network_views(frame_bgr, size=None):
    # Mean activation of a few stages and the centre heatmap, resized to the frame.
    size = size or card["input"]["recommended_size"]
    h, w = frame_bgr.shape[:2]
    s = size / max(h, w)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:round(h * s), :round(w * s)] = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                                                      (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR)
    x = (torch.from_numpy(canvas).permute(2, 0, 1)[None].to(dev).float() - detector.mean) / detector.std
    c2 = net.stage1(net.stem(x))
    c3 = net.stage2(c2)
    c4 = net.stage3(c3)
    c5 = net.spp(net.stage4(c4))
    hm = torch.sigmoid(net(x)[0])
    fy, fx = round(h * s) / size, round(w * s) / size  # valid (not padded) part of every map

    def to_frame(t, energy=True):
        m = t[0].abs().mean(0) if energy else t[0, 0]
        m = m.float().cpu().numpy()
        m = m[:max(1, round(m.shape[0] * fy)), :max(1, round(m.shape[1] * fx))]
        if energy:
            m = (m - np.percentile(m, 1)) / (np.percentile(m, 99) - np.percentile(m, 1) + 1e-9)
        return cv2.resize(np.clip(m, 0, 1), (w, h), interpolation=cv2.INTER_LINEAR)

    return {"stage 1, stride 4: edges and texture": to_frame(c2), "stage 2, stride 8": to_frame(c3),
            "stage 3, stride 16: body parts": to_frame(c4), "stage 4 + SPP, stride 32: people in context": to_frame(c5),
            "centre heatmap (output)": to_frame(hm, energy=False)}


examples = [pairs[0][0], pairs[0][1]] + ([pairs[1][0], pairs[1][1]] if len(pairs) > 1 else [])
fig, axes = plt.subplots(len(examples), 6, figsize=(27, 3.9 * len(examples)), squeeze=False)
for row_axes, r in zip(axes, examples):
    img = cv2.imread(str(data_dir / r.file), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    row_axes[0].imshow(rgb)
    row_axes[0].set_title(f"{Path(r.file).name}: {r.level}, {r['count']} people", fontsize=9,
                          color=LEVEL_COLORS[r.level], fontweight="bold")
    for ax, (name, m) in zip(row_axes[1:], network_views(img).items()):
        if name.startswith("centre"):
            ax.imshow(rgb)
            ax.imshow(m, cmap="inferno", alpha=0.65, vmin=0, vmax=1)
        else:
            ax.imshow(m, cmap="viridis", vmin=0, vmax=1)
        ax.set_title(name, fontsize=9)
    for ax in row_axes:
        ax.axis("off")
fig.tight_layout()
fig.savefig(out_dir / f"{RUN_NAME}_spatial_features.png", dpi=80)
plt.show()
"""))

cells.append(md(r"""### 4.4 Cross-check with traditional computer vision: straight lines and vanishing points
The horizon in section 2 was estimated from the **people** alone. Traditional computer vision gets it from the
**scene**: parallel lines on the ground and on buildings (kerbs, paths, floor tiles, rooflines) meet in the image at
a **vanishing point**, and vanishing points of horizontal directions lie on the horizon. If both methods agree, the
geometry is not an artefact of the detector.

Steps, all classical: grey image → Gaussian blur → **Canny** edges (edges inside person boxes are removed: people
are not scene structure) → **probabilistic Hough transform** for straight segments → drop near-vertical and
near-horizontal segments → **RANSAC**: intersect two random segments, count how many segments (weighted by length)
point at that intersection within `VP_TOL_DEG`, keep the best → refine by least squares over its inliers. With no
camera roll, the horizon is the image row of that vanishing point.

The comparison: how far the **line-based horizon** is from the **people-based horizon**, against a naive guess (the
horizon at the image centre), in shares of the image height, over all calibrated images where a vanishing point was
found. Both methods are noisy on casual photos: the people-based one assumes average heights, and the line-based one
can lock onto lines that are not horizontal in the world (railings on stairs, umbrella edges). The question is
whether they agree *more than chance*. The figure shows the first pair from 4.1 and the two images with the most
line support.
"""))

cells.append(code(r"""VP_TOL_DEG = 2.0


def vanishing_point(gray, person_boxes, iters=800, seed=0):
    h, w = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    for x1, y1, x2, y2 in person_boxes.astype(int):
        edges[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 0
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=int(0.06 * max(h, w)), maxLineGap=4)
    out = {"edges": edges, "segments": np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4).astype(float), "vp": None}
    if segs is None:
        return out
    seg = out["segments"]
    d = seg[:, 2:] - seg[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
    keep = (np.abs(ang - 90) > 20) & (np.minimum(ang, 180 - ang) > 5)
    out["used"] = keep
    if keep.sum() < 4:
        return out
    s, d, length = seg[keep], d[keep], length[keep]
    dirs, mid = d / length[:, None], (s[:, :2] + s[:, 2:]) / 2
    lines = np.cross(np.c_[s[:, :2], np.ones(len(s))], np.c_[s[:, 2:], np.ones(len(s))])
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    rng, best = np.random.default_rng(seed), (0.0, None)
    cos_tol = np.cos(np.radians(VP_TOL_DEG))
    for _ in range(iters):
        i, j = rng.choice(len(s), 2, replace=False)
        p = np.cross(lines[i], lines[j])
        if abs(p[2]) < 1e-9:
            continue
        to_vp = p[:2] / p[2] - mid
        to_vp /= np.linalg.norm(to_vp, axis=1, keepdims=True) + 1e-9
        inl = np.abs((dirs * to_vp).sum(1)) > cos_tol
        if length[inl].sum() > best[0]:
            best = (length[inl].sum(), inl)
    if best[1] is None or best[1].sum() < 4:
        return out
    inl = best[1]
    vp = np.linalg.lstsq(lines[inl, :2], -lines[inl, 2], rcond=None)[0]  # least-squares intersection of the inliers
    if not (-1.0 * h <= vp[1] <= 1.2 * h and -2 * w <= vp[0] <= 3 * w):
        return out
    out.update(vp=vp, inlier_segments=s[inl], support=float(length[inl].sum() / max(h, w)))
    return out


cmp_rows = []
for f, res in results.items():
    img = cv2.imread(str(data_dir / f), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    v = vanishing_point(img, res["boxes"])
    if v["vp"] is None:
        continue
    h = img.shape[0]
    cmp_rows.append({"file": f, "people_vs_lines": (res["camera"].horizon - v["vp"][1]) / h,
                     "centre_vs_lines": (h / 2 - v["vp"][1]) / h, "support": v["support"]})
cmp = pd.DataFrame(cmp_rows)
print(f"vanishing point found in {len(cmp)} of {len(results)} calibrated images")
summary = pd.DataFrame({
    "median |error| (share of image height)": [cmp.people_vs_lines.abs().median(), cmp.centre_vs_lines.abs().median()],
    "within 5%": [(cmp.people_vs_lines.abs() < 0.05).mean(), (cmp.centre_vs_lines.abs() < 0.05).mean()],
    "within 10%": [(cmp.people_vs_lines.abs() < 0.10).mean(), (cmp.centre_vs_lines.abs() < 0.10).mean()],
}, index=["horizon from people (section 2)", "naive guess: image centre"])
display(summary.round(3))

fig, ax = plt.subplots(figsize=(8, 3.8))
bins = np.linspace(-0.6, 0.6, 49)
ax.hist(cmp.centre_vs_lines.clip(-0.6, 0.6), bins, alpha=0.5, color="grey", label="image centre")
ax.hist(cmp.people_vs_lines.clip(-0.6, 0.6), bins, alpha=0.7, color="#4ea8de", label="estimated from people")
ax.axvline(0, color="k", lw=0.8)
ax.set(xlabel="horizon minus line-based horizon (share of image height)", ylabel="images",
       title="Does the people-based horizon agree with the vanishing point?")
ax.legend()
fig.tight_layout()
plt.show()

# Shown: the first pair from 4.1, and the two images with the most line support (not the best agreement).
strong = [f for f in cmp.sort_values("support", ascending=False).file if f not in {r.file for r in examples}][:2]
line_files = [r.file for r in examples[:2]] + strong
fig, axes = plt.subplots(len(line_files), 2, figsize=(16, 4.6 * len(line_files)), squeeze=False)
for (ax_e, ax_l), f in zip(axes, line_files):
    res = results[f]
    rgb = read_rgb(data_dir / f)
    v = vanishing_point(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), res["boxes"])
    ax_e.imshow(v["edges"], cmap="gray")
    ax_e.set_title(f"{Path(f).name}: Canny edges (people masked out)", fontsize=9)
    ax_l.imshow(rgb)
    for x1, y1, x2, y2 in v["segments"]:
        ax_l.plot([x1, x2], [y1, y2], color="cyan", lw=1.0, alpha=0.8)
    ax_l.axhline(res["camera"].horizon, color="#4ea8de", lw=1.5, label="horizon from people")
    if v["vp"] is not None:
        for x1, y1, x2, y2 in v["inlier_segments"]:
            ax_l.plot([x1, x2], [y1, y2], color="#e63946", lw=2)
            far = np.array([x1, y1]) if np.hypot(x1 - v["vp"][0], y1 - v["vp"][1]) < np.hypot(x2 - v["vp"][0], y2 - v["vp"][1]) else np.array([x2, y2])
            ax_l.plot([far[0], v["vp"][0]], [far[1], v["vp"][1]], color="#e63946", lw=0.6, ls=":")
        ax_l.plot(*v["vp"], "*", color="orange", ms=14, mec="k")
        ax_l.axhline(v["vp"][1], color="orange", lw=1.5, ls="--", label="horizon from vanishing point")
        gap = (res["camera"].horizon - v["vp"][1]) / rgb.shape[0]
        ax_l.set_title(f"{len(v['segments'])} Hough segments (cyan), RANSAC inliers (red), vanishing point (star); "
                       f"horizon gap {gap:+.1%} of height", fontsize=9)
    else:
        ax_l.set_title(f"{len(v['segments'])} Hough segments (cyan): no reliable vanishing point "
                       "(too few converging lines)", fontsize=9)
    ax_l.set_xlim(0, rgb.shape[1])
    ax_l.set_ylim(rgb.shape[0], 0)
    ax_l.legend(fontsize=8, loc="lower right")
    for ax in (ax_e, ax_l):
        ax.axis("off")
fig.tight_layout()
fig.savefig(out_dir / f"{RUN_NAME}_spatial_lines.png", dpi=80)
plt.show()
"""))

cells.append(md(r"""## 5. Your own photos (optional)
Set `IMAGES_DIR` to a folder of photos, e.g. expo halls, park paths or event entrances, and every photo gets the same
analysis. A photo needs at least `MIN_CALIB_PEOPLE` standing people with visible feet for the calibration. For a
fixed camera, measure the floor once with `scripts/calibrate.py` instead.
"""))

cells.append(code(r"""if IMAGES_DIR:
    files = sorted(p for p in Path(IMAGES_DIR).expanduser().iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for p in files:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        res = analyse(img)
        if "error" in res:
            print(f"{p.name}: skipped ({res['error']}, {len(res['boxes'])} people detected)")
            continue
        fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.4, 1]})
        show(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), res, a, b, f"{p.name}: {res['level']} ({res['count']} people)")
        fig.tight_layout()
        plt.show()
else:
    print("IMAGES_DIR is empty: set it to analyse your own photos")
"""))

cells.append(md(r"""## 6. What this shows
- **The head count does not decide the level.** Among images with the same number of detected people, the level
  ranges from OK to CRITICAL (section 4). What decides it is the floor area those people have, and how close they
  stand to each other, both measured in metres after the ground-plane mapping.
- **Open spaces stay OK, tight spaces escalate.** In the matched pairs (4.1) the open scene has people metres apart
  on a large floor; the tight scene has the same number of people with neighbours inside each other's personal
  radius.
- **The geometry is visible and checkable.** The projected floor grid follows the ground in the photos, and the
  horizon estimated from the people can be compared with the vanishing point found by classical line detection
  (Canny + Hough + RANSAC, section 4.4).
- **The detector's features** go from edge and colour filters in the first layer to whole people in context, and end
  in one heatmap peak per person (4.3).
- **Which metric fires.** In these photos the elevated levels come from **proximity** (people inside each other's
  personal radius), not from density. The zone here is the whole visible floor, which is large compared with a tight
  group, so density stays low. With hand-drawn zones around the walkable area (a corridor, a gate), density and
  occupancy become the deciding metrics, as intended in `configs/settings.yaml`.
- **Limits.** The calibration here is estimated from the people themselves (average height, assumed field of view,
  flat floor), so it is a demonstration, not a measurement (sensitivity in 4.2). For the real system, every camera
  is calibrated with known floor points (`configs/cameras/*.yaml`), and zones are drawn around the walkable floor.
"""))

nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbformat.validate(nb)
nbformat.write(nb, out)
print("wrote", out)
