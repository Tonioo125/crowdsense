# CrowdSense

**Space-aware crowd detection from a single camera.** Instead of only counting heads, CrowdSense checks whether
people have enough room for the space they are in and how fast they are moving. The person detector at its core is
**trained from scratch**: no pretrained weights and no YOLO code or models.

| Section | |
|---|---|
| [1. Introduction](#1-introduction) | the problem and the goal |
| [2. About the Dataset](#2-about-the-dataset) | COCO 2017 persons, crowded subset |
| [3. Methods](#3-methods) | detector, training recipe, crowd metrics |
| [4. Performance Analysis](#4-performance-analysis) | evaluation protocol, results, compression, field test |
| [5. Coding](#5-coding) | repository layout, setup, how to run, live demo with a camera or phone |
| [6. Terms explained](#6-terms-explained) | every technical term, and why we use it (e.g. why AP50) |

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
> builds the comparison table and figures. (The [terms and the reasons for each measure](#6-terms-explained) are
> explained in Section 6.)

**Baseline** (WIDTH 0.75, 640 px, 80 epochs, best epoch 70, 4.8 h of training):

| split | AP50 ↑ | MR⁻² ↓ | recall (any score) ↑ | precision @ thr ↑ | recall @ thr ↑ | F1 @ thr ↑ |
|---|---|---|---|---|---|---|
| minival (1,000 images, 8,371 people) | 0.710 | 0.729 | 0.871 | 0.739 | 0.682 | 0.709 |
| test (944 images, 8,056 people) | **0.720** | **0.723** | 0.872 | 0.759 | 0.683 | **0.719** |

The operating threshold is 0.352, the best F1 on minival. At that threshold the detector finds about two thirds of
the annotated people, and three out of four of its detections are real people.

> **These AP numbers understate the deployed model by about 3 points.** Notebook 02 evaluates under bf16 mixed
> precision (`torch.autocast`). bf16 keeps only 8 significant bits (2–3 decimal digits), so neighbouring heatmap cells round to the same
> value, flat peaks survive the 3×3 peak search twice, and about 650 duplicate detections appear on minival. The
> exported model runs in full precision (FP32), where minival AP50 is **0.736** instead of 0.710 (measured with ONNX
> Runtime in notebook 07). The tables keep the notebook-02 numbers so that every run is compared in the same way.

**Counting** (test, at the counting threshold 0.34; from `crowd_breakdown_test.csv`). On images with crowd regions
much of the error is real people COCO left unannotated, so the first row is the fair counting score:

| test images | images | AP50 ↑ | count MAE ↓ | count bias |
|---|---|---|---|---|
| without crowd regions | 717 | 0.682 | **2.07** | −0.40 |
| with crowd regions | 227 | 0.777 | 20.25 | +19.17 |
| all | 944 | 0.720 | 6.44 | +4.30 |

On images where every person is annotated the count is off by about 2 people (median relative error 25%), with
almost no bias. On images with crowd regions the detector "over-counts" by 19: these are mostly people inside the
crowd regions that the annotators did not box one by one.

**Speed and size** (batch 1, network + decoding, 640 px):

| params | GFLOPs | file | GPU (RTX 4070 Laptop), bf16 | GPU, FP32 | CPU (i9-13900H), PyTorch FP32 | CPU, ONNX Runtime FP32, 4 threads |
|---|---|---|---|---|---|---|
| 2.45 M | 11.8 | 9.8 MB | 5.5 ms | 6.2 ms | 47 ms | 32 ms |

**Input size.** The experiment we ran instead of the planned ablations (see below):

| | train size | test size | GFLOPs | minival AP50 | minival MR⁻² | recall (any score) |
|---|---|---|---|---|---|---|
| baseline | 640 | 512 | 7.5 | 0.693 | 0.722 | 0.832 |
| **baseline (chosen)** | 640 | **640** | 11.8 | 0.710 | 0.729 | 0.871 |
| baseline | 640 | 800 | 18.4 | 0.720 | 0.730 | 0.899 |
| baseline | 640 | 960 | 26.4 | 0.705 | 0.746 | 0.914 |
| train800 (retrained) | 800 | 800 | 18.4 | 0.710 | 0.722 | 0.866 |

- Testing the 640 px model at 800 px gains 1 point of AP50 for 56% more compute. Retraining at 800 px (`train800`,
  70 epochs, 5.9 h) gains nothing on COCO (test AP50 0.714 vs 0.720).
- On MOT20 crowd video at 640 px, train800 is slightly worse: AP50 (half-visible) 0.779 vs 0.798, people found 84%
  vs 87%, crowd level correct 83% vs 85% of frames. **The baseline at 640 px stays the default.**

**Ablations not run.** The planned one-change ablations (no mosaic, centre-only box regression, width 0.5 and 1.0,
512 px training, learning rate 2e-3, more training images) did not fit in the three-week budget, since each full run
takes 5–6 GPU hours. Their commands are in [notebooks/README.md](notebooks/README.md). Two comparisons come free with
every run: EMA vs raw weights (`AP50` vs `AP50_raw` in `metrics.csv`) and the test input-size sweep above
(`input_size_sweep_minival.csv`).

### 4.3 Error analysis

Notebook 03 breaks the test results down (figures in `runs/analysis/`).

**Who is missed: small and hidden people.** Recall on the test split, by person height (in pixels at 640 px input)
and by visibility (visible keypoints / 17):

| person height | < 8 px | 8–16 | 16–32 | 32–64 | 64–128 | > 128 px |
|---|---|---|---|---|---|---|
| people | 151 | 577 | 1,240 | 1,939 | 1,909 | 2,240 |
| recall, any score | 0.29 | 0.58 | 0.77 | 0.87 | 0.94 | 0.98 |
| recall at the threshold | 0.16 | 0.40 | 0.58 | 0.69 | 0.76 | 0.78 |

| visible | 0–25% | 25–50% | 50–75% | 75–100% |
|---|---|---|---|---|
| recall, any score | 0.92 | 0.98 | 0.98 | 0.99 |
| recall at the threshold | 0.43 | 0.75 | 0.88 | 0.95 |

- People under 16 px tall are mostly missed: at that size a person covers fewer than 4 output cells.
- Hidden people are *found* (recall 0.92 at any score) but with **low scores**, so at the threshold only 43% of the
  mostly hidden people are kept. Lowering the threshold would find them but also add false alarms. This is the
  trade-off the F1 threshold settles.

**False positives.** Of the detections above the threshold that match no person: 51% are on background (no
person there, or an unlabelled one), 26% are poor localisation (a real person, but the box overlaps it by less than
IoU 0.5), and 22% are duplicates (a second box on an
already-matched person; the second-box filter of Section 3.3 removes most of these in the pipeline).

**Counting.** On images where every person is annotated, the mean absolute count error is 2.1 people and the median
relative error 25%. Notebook 03 also tried two other count estimators (scaling the count, and a regression on the
score histogram) at 640, 800 and 960 px. The score histogram has a lower average error (minival 2.02 vs 2.20), but it
under-counts the denser images with 10 or more people by 1.6 people on average, where the plain threshold is almost
unbiased (+0.3). For a safety system a lower average bought by under-counting crowds is the wrong trade, so the rule
in notebook 03 rejects it and the pipeline keeps the plain threshold at 640 px.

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

### 4.5 Model compression for embedded devices

Many places where crowds gather (a station gate, a ride queue) would run CrowdSense on a small computer next to the
camera, without a GPU. Notebook 07 ([07_model_compression.ipynb](notebooks/07_model_compression.ipynb)) makes the
detector smaller and faster for such CPU-only devices and measures what it costs in accuracy.

**Method: post-training static INT8 quantization** with ONNX Runtime, so no retraining is needed.
- Weights are stored as 8-bit integers per output channel (QInt8). Activations are 8-bit (QUInt8), with ranges set by
  running 300 training images through the model (MinMax calibration). The format is QDQ (quantize/dequantize nodes),
  which most runtimes and NPUs understand.
- The 4 convolutions of the two **heads stay in FP32**. Quantizing them too loses 4.9 AP50 points, because the
  heatmap needs fine score steps to separate a person's peak from its neighbours. Keeping them in FP32 costs only
  0.16 MB.

**Results** (minival, 640 px; AP50 measured in FP32/INT8 by ONNX Runtime; CPU: Intel i9-13900H):

| model | file | AP50 | Δ AP50 | CPU 1 thread | CPU 4 threads |
|---|---|---|---|---|---|
| FP32 | 9.81 MB | 0.736 | – | 98.2 ms | 29.1 ms |
| INT8, all layers | 2.64 MB | 0.688 | −4.9 points | 54.9 ms | 22.0 ms |
| **INT8, heads FP32 (deployed)** | **2.80 MB** | **0.734** | **−0.3 points** | 65.0 ms | 27.1 ms (37 fps) |

**3.5× smaller and 1.5× faster on one CPU core** (1.1× on four), for 0.3 AP50 points. On top of that, a smaller
input trades accuracy for speed on weaker devices (INT8 with FP32 heads; FP32 at the same input for comparison):

| input | GFLOPs | AP50 | Δ AP50 vs FP32 640 | CPU 1 thread | CPU 4 threads | FP32, 1 / 4 threads |
|---|---|---|---|---|---|---|
| 640 px | 11.8 | 0.734 | −0.3 | 65.0 ms | 27.1 ms | 98.2 / 29.1 ms |
| 512 px | 7.5 | 0.712 | −2.4 | 51.8 ms | 16.5 ms | 72.1 / 19.1 ms |
| 416 px | 5.0 | 0.671 | −6.6 | 33.6 ms | 10.8 ms | 48.4 / 12.4 ms |
| 320 px | 2.9 | 0.608 | −12.9 | 17.1 ms | 6.2 ms | 23.2 / 7.1 ms |

Times vary by up to about 20% between runs, because this CPU mixes fast and slow cores (Intel's performance and
efficiency cores) and a run may land on either: INT8 at 512 px on one thread took 42.6 ms in one run and 51.8 ms in
another. Compare rows of the same run, as in these tables; AP50 does not change between runs.

- **Recommendation:** INT8 at 640 px where the CPU allows it, 512 px for slower boards. Below 416 px small people are
  lost quickly. We had no embedded board to measure on: a small ARM board's CPU is several times slower than this
  laptop CPU, so these times are a lower bound for it.
- The INT8 models are in `runs/detector/baseline/compressed/` (`detector_int8_<size>.onnx`), with the full table in
  `compression_results.csv`.

### 4.6 Test on footage from outside the benchmarks

To see how CrowdSense behaves on scenes like a ride queue, we ran notebook 05 on free stock clips from
[Pexels](https://www.pexels.com) (Pexels licence) and on the densest 30 s of MOT20-05. Results are in
`runs/demo_queue/`, `runs/demo_dense/` and `runs/demo_critical/`.

| scene | camera | people (mean / max) | local density /m² | levels (share of time) |
|---|---|---|---|---|
| queue along a shopping street | hand-held, eye level | 19 / 25 | 1.1 | OK 100% |
| crowd in front of a fairground ride, night | hand-held, eye level | 21 / 34 | 1.5 | OK 93%, BUSY 7% |
| crowd at an airport boarding gate | eye level | 14 / 21 | 1.2 | OK 100% |
| packed pedestrian street | slightly raised | 33 / 43 | 1.3 | OK 100% |
| busy shopping mall | fixed, from an upper floor | 120 / 185 | 2.2 | OK 23%, BUSY 77% |
| crowd waiting at a crossing (Shibuya) | fixed, raised, across the street | 50 / 106 | 2.6 | OK 2%, BUSY 23%, CROWDED 65%, **CRITICAL 10%** |
| dense plaza at night (MOT20-05, densest 30 s) | fixed, about 8 m up, camera file | 183 / 226 | 3.9 | CROWDED 74%, **CRITICAL 26%** |

The floor was estimated from the people in each clip, except for MOT20-05, which used its camera file
(`configs/cameras/mot20-05.yaml`, itself estimated from the annotated people, not measured).

- **The detector works on all of them:** it finds the people in the queue, in the dark at the fairground and in the
  mall seen from above, at 5–8 ms per frame.
- **The camera position decides the levels.** Every clip filmed at eye level stays OK, even the visibly packed
  boarding gate and street queue. From eye level all heads line up near the horizon, so the floor estimate cannot
  tell near from far: the 1–2 m wide queue spreads over 469 m² on the floor plan and its density comes out far too
  low. A hand-held camera also moves, which breaks a floor estimated in the first seconds.
- **From a fixed, raised camera the levels follow the scene.** The mall is BUSY. The crowd waiting at the crossing
  reaches CROWDED and, while it is packed at the kerb, CRITICAL: 72% of the people there have someone within their
  personal radius. The densest part of MOT20-05 is CRITICAL 26% of the time, through local density above 4
  people/m² and proximity.
- **For a ride queue:** mount the camera high above the queue lane, calibrate it with measured floor points
  (Section 5.5) and make the zone the lane itself (`ZONES_PX`). In a queue, standing close is normal (Fruin's levels of service
  for queues allow much less space per person than for walkways), so the queue zone needs its own thresholds,
  above all for proximity (`overrides` in the camera file). We could not test this: no free footage of a ride queue
  filmed from above was available.
- **Zones drawn by hand** (`runs/demo_zones/`). The automatic zone of the Shibuya clip (264 m²) ends about 21 m from
  the camera, a little beyond where people are regularly detected; the street behind the crossing, also full of
  people, is outside it. Drawn with `ZONES_PX` as two zones, the crossing (82 m²) and the far street (168 m²), the
  clip is OK 1%, BUSY 12%, CROWDED 57%, CRITICAL 30%: the crossing zone fits the packed area, so its occupancy is
  higher. The far street mostly stays OK, but not because it is empty: people 25–40 m away are only 13–20 px tall at
  the detector's input and, half hidden, most of them are missed. A zone can be drawn anywhere, but it is only
  measured well where people are large enough to be detected (Section 4.3).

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
                  webcam_stream.py (laptop camera as a stream, for WSL)
                  generators of notebooks 04–07 and of the Kaggle notebook
src/crowdsense/   pipeline modules: detector, tracker, geometry, motion, metrics, evaluation, pipeline
configs/          settings.yaml (thresholds) · cameras/*.yaml (zones, calibration)
tests/            unit tests for geometry, calibration, motion, metrics, tracker, evaluation, pipeline
docs/             CrowdSense_explainer.pdf (every step with diagrams and results)
                  CrowdSense_presentation.pptx (slides) · PLAN.md (roadmap) · TASKS.md (3-week task split)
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

**Live demo with a laptop camera or a phone** (notebook 06, parameter `SOURCE`):

- **Linux or Windows directly:** `SOURCE = 0`, the first camera.
- **Windows with WSL2:** Linux under WSL cannot see the laptop camera. Run the small streaming server with Python on
  *Windows* (it needs `pip install opencv-python` there). It serves the camera over HTTP as an MJPEG stream:
  ```
  python scripts\webcam_stream.py          # prints the stream address; --camera 1 for a second camera
  ```
  Then use `SOURCE = "http://<windows-ip>:8080/video"`, where `<windows-ip>` is what
  `ip route show default | awk '{print $3}'` prints inside WSL. If the page stays black, the camera's privacy shutter
  or the vendor's camera privacy mode is on (the server prints a warning). If WSL cannot connect, Windows Firewall
  is blocking that Python: allow it for private networks.
- **A phone:** install an IP camera app (for example IP Webcam on Android), start its server and use
  `SOURCE = "http://<phone-ip>:8080/video"`. The phone and the computer must reach each other. Home Wi-Fi works.
  Public and campus Wi-Fi usually block traffic between devices, so there connect the computer to the phone's
  hotspot (the video then stays local and uses no mobile data).
- **For a real-world test** (a queue, an entrance), it is better to *record* a clip with the phone fixed high above
  the area and process it afterwards with notebook 05 (`VIDEOS`, plus `CAMERAS` for a calibrated camera); see
  Section 4.6 for why the camera position matters.

**Zones.** Without a camera file, the zone is estimated as well: the visible floor from the bottom of the image to a
little beyond where people are regularly seen (in each frame the second-farthest person, at its 80th percentile over
the frames), but no farther than where one pixel covers 15 cm of floor (`MAX_FLOOR_M_PER_PX`). Notebook 05 works it
out from the whole clip. In notebook 06 it starts from the first seconds and grows every 5 s when people keep
appearing farther away; it never shrinks. (`crowdsense-run` still uses the older rule: 1.15 × the 90th-percentile distance of the
people seen while it estimates the floor, + 1 m.) To choose the area yourself (a queue lane, a platform, the street behind a
crossing), draw zones with `ZONES_PX`, in pixels of the video or as fractions of its width and height:

```python
# notebook 05: per video file stem; notebook 06: the dict for the one source
ZONES_PX = {"pexels_19743475": {
    "crossing":   [[0, 0.68], [1, 0.66], [1, 1], [0, 1]],
    "far street": {"polygon": [[0.52, 0.66], [0.55, 0.50], [0.80, 0.50], [0.92, 0.66]],
                   "overrides": {"levels": {"proximity": [0.5, 0.7, 0.9]}}}}}   # optional: own thresholds
```

Polygons are cut at the horizon and mapped to the floor; each zone gets its own level, and the dashboard shows the
worst. A zone can be drawn beyond the 15 cm-per-pixel limit, but people there are small and many are missed
(Section 4.6).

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

## 6. Terms explained

Every technical term used above, what it means, and **why we chose it**.

### 6.1 Measuring the detector

| term | what it is | why we use it |
|---|---|---|
| **IoU** (intersection over union) | overlap area of two boxes ÷ the area they cover together; 1 = identical | Decides whether a detection "hit" a person. It does not depend on size, so a 20 px and a 400 px person are judged alike. |
| **Precision, recall, F1** | precision = share of detections that are real people; recall = share of people that were detected; F1 = their harmonic mean | Precision says how far an alarm can be trusted, recall how many people the count misses. F1 is high only when both are, so the threshold with the best F1 on minival (0.352) becomes the operating threshold. |
| **AP50** | average precision at IoU ≥ 0.5: the area under the precision–recall curve traced by lowering the score threshold step by step; 1 is perfect | *Why AP and not one threshold:* it scores the model over all thresholds, so comparing two runs does not depend on where a threshold happens to sit. *Why IoU 0.5 and not COCO's stricter AP@[0.5:0.95]:* CrowdSense needs to know that a person is there and roughly where they stand; a box a few pixels too wide changes nothing on the floor plan. A stricter IoU rewards pixel-perfect boxes we never use, and punishes boxes of half-hidden people whose true outline nobody knows (annotators disagree there too). *Why it is comparable:* crowd and pedestrian benchmarks (CrowdHuman, CityPersons) report AP at IoU 0.5. |
| **MR⁻²** (log-average miss rate) | the share of people missed, averaged in log space at 9 false-alarm rates between 0.01 and 1 per image; lower is better | The standard measure of pedestrian detection (Caltech, CityPersons, CrowdHuman). AP is dominated by the easy, confident part of the curve. MR⁻² looks at the region of few false alarms where a deployed system runs, and it counts misses, the expensive error in crowd safety: an under-count hides danger. |
| **Recall at any score** | the share of people that get a detection at some score | The ceiling of what a lower threshold could recover. 0.87 here against 0.68 at the threshold shows that most misses are people with low scores, not people the model never sees. |
| **Count MAE and bias** | mean absolute difference between counted and annotated people per image; bias = mean signed difference (+ = too many) | The pipeline uses counts and positions, not AP. MAE says how far off a count is. The bias says whether it under- or over-counts, which matters for safety: under-counting is worse. |
| **minival and test split** | minival: 1,000 training images held out; test: COCO val2017, used once at the end | Every choice (epoch, threshold, input size, count estimator) is made on minival, so the test numbers are not tuned to the test images and honestly estimate how the model does on new ones. |
| **Ignore regions** (`iscrowd`) | areas that COCO marks as a crowd without boxing each person | Penalising detections there would teach the model that real people are background. Ignoring them keeps both training and scoring fair. |
| **Ablation** | a run that changes exactly one setting from a reference run | Isolates the effect of one design choice. |

### 6.2 The detector

| term | what it is | why we use it |
|---|---|---|
| **Anchor-free centre heatmap** (CenterNet / TTFNet) | for every 4 × 4 px cell, a score for "a person's centre is here" plus the distances to the four sides of the box | One peak per person gives fast, simple decoding, with no anchor boxes to tune. It suits many small people standing close together. |
| **NMS** (non-maximum suppression) | the usual post-processing step that deletes a box when it overlaps a box with a higher score | We do *not* use it. In a crowd, heavily overlapping boxes are often two different people, and NMS would delete one of them. Heatmap peaks already give one detection per person. |
| **Stride 4** | the output grid is 4× coarser than the input (160 × 160 cells for 640 px) | At stride 8, 11% of the people have their centre in the same or a neighbouring cell as someone else and could merge. At stride 4 it is 2.3%. |
| **CSP, SPP, FPN** | CSP stage: half the channels go through the residual blocks, half skip them. SPP: max-pools of several sizes for wide context. FPN: a top-down path that brings deep features back to the fine grid | CSP keeps most of the accuracy for about half the compute. SPP lets a cell see enough context for big, close-up or half-hidden people. FPN gives small people a fine output grid with deep features. |
| **Focal loss** | a cross-entropy that down-weights easy, already-confident cells | 25,600 cells per image, almost all background. Without it the easy background dominates the loss and the few person centres are learnt slowly. |
| **GIoU loss** | 1 − generalised IoU between the predicted and the true box | Trains the boxes on the same overlap idea used for scoring. It does not depend on box size, so small and large people count equally. |
| **TTFNet Gaussian targets** | box regression trained on every cell inside a person's Gaussian, weighted by it, not only on the centre cell | Many more training signals per person, which makes training converge in fewer epochs (Liu et al., 2020). That matters when training from scratch on a short schedule. |
| **Mosaic augmentation** | four training images cut and joined into one | More people, scales and backgrounds per batch. It is switched off for the last 10 epochs so the model finishes on normal images. |
| **EMA weights** | an exponential moving average of the weights over the training steps | Smoother and usually more accurate than the weights of the last step, at no extra cost. It is the model we keep. |
| **Mixed precision (bf16)** | 16-bit "brain float" arithmetic for most of the training | Faster and uses less GPU memory, with the same range as FP32, so training stays stable. Its coarse rounding costs about 3 AP50 points at evaluation (Section 4.2), so the exported model runs in FP32. |
| **Training from scratch** | all weights start random (Kaiming initialisation); no pretrained weights | A project rule. He et al. (2019) showed it reaches the accuracy of pretrained models given normalisation and a long enough schedule. |
| **Parameters, GFLOPs** | the number of learned weights (2.45 M); billions of multiply-adds per image (11.8 at 640 px) | Hardware-independent measures of size and compute. They decide whether the model fits a small device's memory and how fast it can run there. |
| **Latency, fps** | the time per frame in milliseconds; frames per second | A camera delivers 25–30 frames per second, and the whole pipeline must keep up for live use. |

### 6.3 From people to crowd levels

| term | what it is | why we use it |
|---|---|---|
| **Foot point** | the bottom-centre of a person's box | It is the only point of a standing person that lies on the floor, so it is the point the homography can place. |
| **Homography** | a 3 × 3 matrix that maps image pixels on a flat floor to floor positions in metres | Perspective makes distant people look packed together. On the floor in metres, density and distances mean the same everywhere in the image. |
| **Calibration from the people** | estimating the camera's height and tilt from how big upright people look at different heights in the image, assuming they are 1.70 m tall | Works without measuring anything at the venue. It needs a fixed camera that looks down on the people (Section 4.6). |
| **Tracker** (Kalman filter, Hungarian matching, ByteTrack-style second round) | links the detections of consecutive frames into one track per person | Walking speed needs the same person in several frames. Counts get steadier: a one-frame miss is bridged, and a one-frame false alarm never becomes a person. The second matching round with low-score boxes keeps following half-hidden people. |
| **MOTA** | tracking accuracy: 1 − (misses + false alarms + identity switches) ÷ people | The standard single number for multi-object tracking (CLEAR MOT). |
| **Density** | people per m² of a zone | The basic measure of crowd safety (Fruin, Still), comparable between places of any size. |
| **Local density** | people per m² around each person (a Gaussian kernel of radius 0.7 m); the zone reports the 90th percentile over its people | A zone average hides one packed spot in a large, half-empty area. Helbing et al. (2007) used this local measure to analyse crowd disasters. The 90th percentile ignores a stray outlier but still sees the densest tenth of the crowd. |
| **Proximity** | the share of people who have someone inside their personal radius (0.5 m standing, 0.8 m walking, 1.2 m running), counted only where the local density is at least 1.5 people/m² | Close contact is how pressure builds up in a crowd, and faster people need a larger radius. The density gate stops two friends walking side by side from raising the level of an empty hall. |
| **Occupancy** | the space people need (0.75 m² standing, 2.3 m² walking, 4.0 m² running) ÷ the zone's area | Unlike density it accounts for motion: 100 people walking need about three times the room of 100 people standing. |
| **Fruin levels of service** | J. J. Fruin's (1971) A–F scale of space per person, for walkways and for queues | An established standard of pedestrian planning. Our thresholds come from it, so OK / BUSY / CROWDED / CRITICAL mean something beyond this project. |
| **Worst metric, minimum people, smoothing** | the zone takes the worst level of its four metrics; with fewer than 3 people it is always OK; displayed values are smoothed over frames | Taking the worst is conservative: one sign of danger is enough. The minimum avoids alarms from two people standing together. Smoothing stops the level from flickering between frames. |
| **Macro-F1** (levels) | F1 of each level, averaged over the levels | Levels are unbalanced (mostly OK). Plain accuracy would reward always answering OK. Macro-F1 weighs a rare CRITICAL as much as OK. |

### 6.4 Compression and deployment

| term | what it is | why we use it |
|---|---|---|
| **FP32, INT8** | 32-bit floating point numbers; 8-bit integers | INT8 weights take a quarter of the memory, and integer arithmetic is faster on CPUs and on the NPUs of embedded boards. |
| **Post-training static quantization** | converting the trained FP32 model to INT8, with the activation ranges measured on calibration images | No retraining, which suits a three-week project. Quantization-aware training (retraining with simulated INT8) is only worth it when the loss is large; ours is 0.3 points. |
| **Per-channel weights** | a separate INT8 scale for each output channel of a convolution | Channels have very different ranges, and a single scale per layer would crush the small ones. |
| **Calibration images** (quantization) | 300 training images run through the model to record the range of every activation | The INT8 ranges must cover real activations. Using training images keeps the evaluation images untouched. |
| **ONNX, ONNX Runtime** | a portable model file format, and a fast engine that runs it | Runs on x86 and ARM CPUs and on many NPUs without PyTorch: the usual path to an embedded device. |
| **TorchScript** | a PyTorch model saved together with its code | One file with preprocessing, network and decoding, used by the Python pipeline on the GPU. |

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
- Shao et al., *CrowdHuman: A Benchmark for Detecting Human in a Crowd*, 2018; Zhang, Benenson, Schiele, *CityPersons*,
  CVPR 2017.
- Dendorfer et al., *MOT20: A Benchmark for Multi Object Tracking in Crowded Scenes*, 2020; Bernardin, Stiefelhagen,
  *The CLEAR MOT Metrics*, 2008.
- Fruin, *Pedestrian Planning and Design*, 1971; Still, *Introduction to Crowd Science*, 2014; Helbing, Johansson,
  Al-Abideen, *Dynamics of Crowd Disasters*, Physical Review E, 2007; Hall, *The Hidden Dimension*, 1966.
