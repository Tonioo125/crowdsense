# CrowdSense

**Space-aware crowd detection from a single camera.** Instead of only counting heads, CrowdSense checks whether
people have enough room for the space they are in and how fast they are moving. The person detector at its core is
**trained from scratch**: no pretrained weights and no YOLO code or models.

| Section | |
|---|---|
| [1. Introduction](#1-introduction) | the problem and the goal |
| [2. About the Dataset](#2-about-the-dataset) | COCO 2017 persons, crowded subset |
| [3. Methods](#3-methods) | detector, training recipe, crowd metrics |
| [4. Performance Analysis](#4-performance-analysis) | evaluation protocol and results |
| [5. Coding](#5-coding) | repository layout, setup, how to run |

---

## 1. Introduction

Crowd monitoring usually means counting people. A count alone does not say whether a place is dangerous: 50 people
in a hall are fine, 50 people in a corridor are not, and people who are walking or running need more room than
people who are standing still. CrowdSense measures how much **space** people have:

- **Density**: people per m² of walkable floor. Image positions are mapped to floor coordinates with a homography,
  so perspective does not distort the measurement.
- **Proximity**: the share of people whose nearest neighbour is inside their personal space.
- **Motion**: standing, walking or running, from each person's tracked speed. Faster people need more space.
- **Occupancy**: the total personal space needed divided by the space available.

Each camera can have several zones, each with its own thresholds. A zone's level (OK / BUSY / CROWDED / CRITICAL)
is the worst level among its metrics.

The pipeline is: **video → person detector → tracker → floor mapping (homography) → speed → crowd metrics**.

**Constraints.** This is a three-week course project by a team of three. The detector must be built and trained from
scratch (no pretrained weights, no YOLO), it must be small enough for real-time use, and all detector work is done in
Jupyter notebooks. The task split is in [docs/TASKS.md](docs/TASKS.md).

## 2. About the Dataset

**Source.** [COCO 2017](https://cocodataset.org) (Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV
2014). Annotations are CC BY 4.0; images come from Flickr under their own licenses. COCO was chosen because it
downloads automatically without registration. CrowdHuman, our first choice, could not be obtained.

**Subset.** Only the class `person`, and only **crowded images with at least 4 annotated people**, the scenes
CrowdSense is meant for. Notebook 01 downloads just these images (about 4 GB, not the full 18 GB archive).

| split | source | images | role |
|---|---|---|---|
| train | COCO train2017 | ~21,700 | training |
| minival | COCO train2017 (held out, seeded) | 1,000 | every decision: checkpoint, threshold, ablations |
| test | COCO val2017 | 944 | evaluated once, at the end of a run |

COCO train2017 has 22,664 images with at least 4 people (193k people). val2017 has 944 (8,056 people).

**Annotations used.**
- **Person boxes** `[x1, y1, x2, y2]`, clipped to the image.
- **Crowd regions** (`iscrowd = 1`): groups too dense to annotate one by one. They become **ignore regions**:
  detections there are neither rewarded nor punished, in training or evaluation.
- **Visibility**: visible body keypoints / 17, from COCO's keypoint labels. It is used only in the error analysis.

**Data quality checks** (notebook 01):
- Every download is decoded and its size checked against the annotation.
- Near-duplicate images across splits are found with a 64-bit difference hash and removed from train/minival.
- Augmented samples and their training targets are plotted before training.

**Exploration** (notebook 01, section 7) motivates the design. Images have a median of about 8 people. A quarter of
the people are shorter than 32 px at 640 px input. Boxes are tall (median width/height ≈ 0.5). Centres of different
people fall in the same or an adjacent output cell 2.3% of the time at stride 4, but 11% at stride 8. That last
number is why the detector predicts at stride 4.

**Limitations.**
- COCO boxes cover only the *visible* part of a person, so for people whose legs are hidden the bottom of the box
  (the "foot point") lies above their feet.
- COCO annotates at most about 15 people per image and marks the rest as crowd regions. It therefore cannot measure
  counting in very dense crowds. MOT20 (dense surveillance crowds, full-body boxes) would be the dataset to add for
  that.

## 3. Methods

### 3.1 Detector: a centre-based, anchor-free network

The detector follows the CenterNet / TTFNet family (Zhou et al., 2019; Liu et al., AAAI 2020).

- On a grid 4× smaller than the input, the network predicts a **heatmap** of person centres. At every cell it also
  predicts the distances **(l, t, r, b)** from that cell to the four sides of the person's box.
- **Decoding** keeps local maxima of the heatmap (3×3 max-pool), takes the top 500, and turns each into a box. There
  is **no box NMS**, so heavily overlapping people are not merged.

| part | design | reason |
|---|---|---|
| backbone | stem + 4 CSP stages of residual blocks (strides 4–32), BatchNorm + SiLU | residual blocks with BatchNorm train well from scratch; the cross-stage-partial split halves each stage's cost |
| context | spatial pyramid pooling (5, 9, 13) | large receptive field for big, close-up people |
| neck | FPN top-down fusion back to stride 4 | small people need a fine output grid |
| heads | heatmap (1 channel) and box distances (4 channels) | |
| size | **2.45 M parameters, 11.8 GFLOPs at 640×640** | nano-class; about 4 ms per image on an RTX 4070 Laptop |

**Training targets (TTFNet).** Each person gets an elliptical Gaussian on the heatmap, sized to its box. Box
regression is trained on *every* cell inside that Gaussian, weighted by it, instead of only the centre cell. This
gives many more training signals per person and converges in far fewer epochs, which matters when training from
scratch on a short schedule.

**Losses.**
- Penalty-reduced focal loss on the heatmap. Cells inside crowd regions get no negative loss.
- GIoU loss on the boxes, weighted by 5.

### 3.2 Training recipe (from scratch)

He et al. (*Rethinking ImageNet Pre-training*, ICCV 2019) showed that detectors trained from scratch can match
pretrained ones, given normalisation and a long enough schedule. We combine:

- **Initialisation:** Kaiming for convolutions. The last BatchNorm in each residual block starts at zero. The
  heatmap bias starts at the prior p = 0.01.
- **Augmentation:**
  - scale jitter (0.5–1.5×) with a random 640×640 crop;
  - mosaic of four crops (probability 0.5, switched off for the last 10 epochs);
  - HSV colour jitter and horizontal flip.

  Boxes that are cut off or smaller than 6 px become ignore regions.
- **Optimisation:**
  - AdamW, learning rate 1e-3, weight decay 0.05 (not applied to norms and biases);
  - 3 warm-up epochs, then cosine decay;
  - batch size 32 and 80 epochs;
  - mixed precision (bf16, or fp16 on older GPUs) and gradient clipping;
  - an exponential moving average (EMA) of the weights.
- **Experiment practice:**
  - fixed seeds, with the configuration, environment and git commit saved per run;
  - minival for all decisions, test evaluated once;
  - per-epoch logging and resumable checkpoints.

  Before the long run, sanity checks must pass:
  - a target round-trip (the representation's ceiling);
  - the expected initial loss (≈ 4.5);
  - overfitting 50 images;
  - a learning-rate range test.

### 3.3 From detections to crowd metrics

- **Floor position:** each detection's foot point is the bottom-centre of its box. A per-camera homography,
  calibrated from known floor points, maps it to floor coordinates in metres.
- **Tracking:** a Kalman filter with Hungarian matching and ByteTrack-style two-stage association links detections
  over time.
- **Motion:** speeds are estimated from floor positions over a time window and classified as standing, walking or
  running.
- **Metrics:** density, local density (a Gaussian kernel around each person), proximity and occupancy are computed
  per zone and compared with the thresholds in [configs/settings.yaml](configs/settings.yaml); the worst metric sets
  the level (OK, BUSY, CROWDED, CRITICAL). The occupancy thresholds follow Fruin's levels of service, and proximity
  only counts in spots that are actually dense, so people walking in pairs do not raise the level.
- **Calibration:** from measured floor points (`scripts/calibrate.py points`), checked against measured distances
  (`calibrate.py check`), or estimated from the people in view when nothing was measured.

## 4. Performance Analysis

### 4.1 Evaluation protocol

Detections are matched greedily by score to unmatched ground truth at IoU ≥ 0.5. A detection inside a crowd region
(intersection over its own area ≥ 0.5) is ignored. The metrics follow the pedestrian-detection protocol (Caltech,
CrowdHuman):

- **AP50**: area under the precision–recall curve (higher is better).
- **MR⁻²**: log-average miss rate between 0.01 and 1 false positives per image (lower is better).
- **Recall**: the share of people found at any score.
- **At the operating thresholds** chosen on minival: precision, recall and F1 at the best-F1 threshold, and
  **people-count error per image** at a separate counting threshold that minimises it. Counting is reported on
  images without crowd regions (where every person is annotated), with crowd regions, and overall.

The evaluation code was checked against an independent reference implementation on 200 random cases (largest
difference 2e-16).

### 4.2 Results

> Results come from `runs/detector/<run>/summary.json` and `model_card.json`, written by notebook 02. Notebook 03
> builds the comparison table and figures. Fill the tables in after training.

**Baseline** (WIDTH 0.75, 640 px, 80 epochs):

| split | AP50 ↑ | MR⁻² ↓ | recall ↑ | F1 @ threshold ↑ |
|---|---|---|---|---|
| minival | | | | |
| test | | | | |

**Counting** (test, at the counting threshold; from `crowd_breakdown_test.csv`). On images with crowd regions part of
the error is real people COCO left unannotated, so the first row is the fair counting score:

| test images | images | AP50 ↑ | count MAE ↓ | count bias |
|---|---|---|---|---|
| without crowd regions | | | | |
| with crowd regions | | | | |
| all | | | | |

**Speed and size** (RTX 4070 Laptop, batch 1, network + decoding):

| params | GFLOPs @ 640 | GPU ms | CPU ms |
|---|---|---|---|
| 2.45 M | 11.8 | | |

**Ablations.** Each row changes one setting from the reference. All runs use 10k images and 40 epochs, compared on
minival.

| run | change | minival AP50 | minival MR⁻² |
|---|---|---|---|
| abl_ref | none | | |
| abl_no_mosaic | no mosaic | | |
| abl_center_reg | centre-only box regression (vs TTFNet Gaussian area) | | |
| abl_w050 | width 0.5 (1.1 M params) | | |
| abl_w100 | width 1.0 (4.3 M params) | | |
| abl_size512 | 512 px input | | |
| abl_lr2e3 | learning rate 2e-3 | | |
| abl_more_data | train on images with ≥ 2 people (~38k) | | |

Some comparisons come free with every run:

- **EMA vs raw weights:** `AP50` vs `AP50_raw` in `metrics.csv`.
- **Test input size:** a 512/640/800/960 px sweep in `input_size_sweep_minival.csv`.

### 4.3 Error analysis

Notebook 03 reports:

- precision–recall and miss-rate–FPPI curves;
- recall by person height and by visibility;
- false positives split into duplicates, poor localisation and background;
- per-image counting error;
- the images with the largest counting errors.

Add its figures (from `runs/analysis/`) here, with a short interpretation of each.

### 4.4 Results on real crowd video (MOT20)

The detector never saw MOT20. `scripts/evaluate_mot.py` runs the whole pipeline on every frame of the four MOT20
training videos and compares it with the annotations (full report: `runs/eval/baseline/report.md`; explained with
figures in [docs/CrowdSense_explainer.pdf](docs/CrowdSense_explainer.pdf)). At 640 px:

| sequence | people per frame | AP50 (half-visible) | people counted | tracker MOTA on annotated boxes | camera from people: distance error | same level as with perfect detection (every box → second boxes removed) |
|---|---|---|---|---|---|---|
| MOT20-01 | 52 | 0.87 | 75% | 0.997 | 7% | 62% → 97% |
| MOT20-02 | 60 | 0.92 | 70% | 0.998 | 1% | 90% → 87% |
| MOT20-03 | 140 | 0.84 | 85% | 0.989 | 8% | 53% → 78% |
| MOT20-05 | 222 | 0.74 | 91% | 0.989 | 6% | 50% → 78% |

- The detector seldom fires on background; its errors are people who are mostly hidden (24% of those less than a
  quarter visible are matched, another 12% are found by a box of their visible part only).
- Removing a person's second box (whole body and upper body, `remove_second_boxes` in `configs/settings.yaml`) fixed
  most of the made-up local density: the level now agrees with the reference in 78–97% of the frames instead of
  50–90%.
- Larger inputs give better boxes (half-visible AP50 0.80 at 640 px, 0.86 at 1280 px) but lower scores, so fewer
  people pass the threshold; 640 px gives the best counts and levels.
- Not measured yet: levels against hand-labelled clips (`scripts/score_levels.py`), a measured calibration and a
  walk test in the demo venue.

## 5. Coding

### 5.1 Repository layout

```
notebooks/        person detector, trained from scratch
  01_data_preparation.ipynb   download COCO persons, splits, checks, exploration
  02_train_detector.ipynb     model, sanity checks, training, evaluation, export
  03_results_analysis.ipynb   run comparison, error analysis, detect() for the pipeline
  04_spatial_demo.ipynb       same head count, different crowd level (floor area and distances)
  05_demo_pipeline.ipynb      the demo: how the detector works, dashboard videos of public clips
  06_live_demo.ipynb          the same dashboard on live video (camera, phone stream, real-time file)
  07_model_compression.ipynb  INT8 quantization and smaller inputs for CPU-only devices (ONNX Runtime)
  README.md                   detailed guide: timings, ablation commands, Kaggle
scripts/          calibrate.py (camera calibration and check) · evaluate_mot.py (MOT20 evaluation)
                  score_levels.py (levels against hand labels) · make_explainer_pdf.py (docs/CrowdSense_explainer.pdf)
                  generators of notebooks 04–06 and of the Kaggle notebook
src/crowdsense/   pipeline modules: detector, tracker, geometry, motion, metrics, evaluation, pipeline
configs/          settings.yaml (thresholds) · cameras/*.yaml (zones, calibration)
tests/            unit tests for geometry, calibration, motion, metrics, tracker, evaluation, pipeline
docs/             PLAN.md (roadmap) · TASKS.md (3-week task split)
data/, runs/      datasets and training outputs (git-ignored)
```

### 5.2 Setup

```bash
git clone https://github.com/Tonioo125/crowdsense.git && cd crowdsense
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # a CUDA build of PyTorch
pip install -e ".[train,dev]"
```

### 5.3 Train and evaluate the detector

Run the notebooks in order, in Jupyter / VS Code or headless with papermill:

```bash
papermill notebooks/01_data_preparation.ipynb runs/01_data.ipynb               # ~20 min, downloads ~4 GB
mkdir -p runs/detector/notebooks
papermill notebooks/02_train_detector.ipynb runs/detector/notebooks/baseline.ipynb -p EXP_NAME baseline
papermill notebooks/03_results_analysis.ipynb runs/03_analysis.ipynb
```

Training takes about 5.5–6 h on an RTX 4070 Laptop limited to 30 W, and less at full power. It can resume after an
interruption (`-p RESUME True`). It also runs on Kaggle's free T4 GPUs. See
[notebooks/README.md](notebooks/README.md) for the ablation commands and Kaggle steps.

### 5.4 Use the trained detector

A run exports `detector.torchscript.pt`, which bundles preprocessing, the network and decoding, plus a
`model_card.json`. Together they are all the pipeline needs. The reference `detect()` is in notebook 03:

```python
detector, card = load_detector(Path("runs/detector/baseline"))
boxes, scores = detect(frame_bgr, detector, card)   # boxes: (N, 4) x1, y1, x2, y2 in pixels
```

### 5.5 Run CrowdSense on video

```bash
pip install -e ".[detect]"            # or run from the repository with PYTHONPATH=src
crowdsense-run --source video.mp4 --camera configs/cameras/hall.yaml --output runs/pipeline/hall.mp4 --log runs/pipeline/hall.csv
crowdsense-run --source 0 --show      # a webcam; without --camera the floor is estimated from the people
```

Calibrate a camera from at least four floor points measured in metres (CSV `u,v,x,y`), then check it against
distances measured separately (CSV `u1,v1,u2,v2,metres`, target ±10%):

```bash
python scripts/calibrate.py points --points hall_points.csv --image hall.jpg --out configs/cameras/hall.yaml
python scripts/calibrate.py check --camera configs/cameras/hall.yaml --pairs hall_check.csv --image hall.jpg
```

To check the levels against people's judgement, label a recorded clip by hand (CSV `start_s,end_s,level`) and score
the pipeline's log: `python scripts/score_levels.py --log runs/pipeline/hall.csv --labels hall_labels.csv` prints the
Macro-F1 and the confusion matrix.

`python -I scripts/evaluate_mot.py` evaluates detection, counting, tracking, calibration and crowd levels on the MOT20
training videos (downloaded to `data/mot20/`), and `python scripts/make_explainer_pdf.py` rebuilds
[docs/CrowdSense_explainer.pdf](docs/CrowdSense_explainer.pdf), which explains every step with diagrams and results.

## References

- Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.
- Zhou, Wang, Krähenbühl, *Objects as Points* (CenterNet), 2019.
- Liu et al., *Training-Time-Friendly Network for Real-Time Object Detection* (TTFNet), AAAI 2020.
- He, Girshick, Dollár, *Rethinking ImageNet Pre-training*, ICCV 2019.
- Wang et al., *CSPNet*, CVPRW 2020; He et al., *Spatial Pyramid Pooling*, TPAMI 2015; Lin et al., *Feature Pyramid
  Networks*, CVPR 2017.
- Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017; Rezatofighi et al., *Generalized IoU*, CVPR 2019.
- Zhang et al., *ByteTrack*, ECCV 2022; Dollár et al., *Pedestrian Detection: An Evaluation of the State of the Art*
  (MR⁻²), TPAMI 2012.
