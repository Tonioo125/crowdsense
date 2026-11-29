# Detector notebooks

A lightweight person detector for CrowdSense, trained **from scratch** (no pretrained weights, no YOLO) on the
crowded images of **COCO 2017**. It is a CenterNet/TTFNet-style anchor-free detector (CSP-ResNet backbone, SPP, FPN to
stride 4) with about 2.5 M parameters and 12 GFLOPs at 640 px. Run the notebooks in order:

| notebook | what it does | time on an RTX 4070 Laptop |
|---|---|---|
| [01_data_preparation](01_data_preparation.ipynb) | download COCO person annotations and the crowded images (≥ 4 people), train/minival/test splits, near-duplicate check, exploration | ~20 min (downloads ~4 GB) |
| [02_train_detector](02_train_detector.ipynb) | data pipeline, model, sanity checks, training, final evaluation, export | ~5.5–6 h for 80 epochs at a 30 W GPU power limit (see below) |
| [03_results_analysis](03_results_analysis.ipynb) | compare runs and ablations, error analysis, people counting, `detect()` for the pipeline | minutes |

## Setup

Any Python 3.10+ environment with a CUDA build of PyTorch (≥ 2.2) works. Install the rest from the repo root:

```bash
pip install -e ".[train]"
```

Then open the notebooks in Jupyter or VS Code and select that environment's kernel.

**Laptops:** plug in and choose the performance power mode before a long run. On battery or in a quiet mode the GPU
can be capped at about 30 W instead of 100+ W, which makes training much slower. Check with
`nvidia-smi --query-gpu=power.draw,enforced.power.limit,clocks.sm --format=csv` while training runs.

## 1. Data

`01_data_preparation.ipynb` downloads everything itself, with no sign-up:

1. the COCO 2017 annotations (253 MB);
2. only the images with at least 4 annotated people, about 23.6k images (~4 GB).

Interrupted downloads resume when you re-run the notebook.

The splits are:
- **train**: ~21.7k crowded train2017 images;
- **minival**: 1,000 crowded train2017 images held out for every decision;
- **test**: 944 crowded val2017 images, evaluated once at the end of a run.

Two properties of COCO to keep in mind:

- **Visible boxes, not full-body boxes.** For people whose legs are hidden, the bottom of the box (the foot point)
  is above their feet.
- **At most about 15 people annotated per image.** Denser groups are marked as *crowd regions*, which training and
  evaluation ignore. COCO therefore does not measure counting in very dense crowds. MOT20 (dense surveillance crowds,
  full-body boxes, a direct 5 GB download from motchallenge.net) would be the dataset to add for that.

## 2. Train the baseline

Run `02_train_detector.ipynb` top to bottom, or headless with papermill. Papermill saves the executed notebook as the
record of the run:

```bash
mkdir -p runs/detector/notebooks
papermill notebooks/02_train_detector.ipynb runs/detector/notebooks/baseline.ipynb -p EXP_NAME baseline
```

Before the long training, the notebook runs these checks and stops if one fails:

- target round-trip: the ceiling of the representation;
- initial loss ≈ 4.5;
- overfitting 50 images;
- a learning-rate range test (look at its plot once).

Expected cost at the 30 W power limit:

- about 85–90 img/s, so about 4 min per epoch on ~21.7k images;
- about 5.5–6 h for the default 80 epochs.

Faster with the GPU at full power. After the first epoch the notebook prints its own estimate of the total time.

- **Interrupted?** Run it again with `-p RESUME True`. `last.pt` holds the model, optimizer, scheduler, EMA and RNG state.
- **Out of GPU memory?** Use `-p BATCH_SIZE 16 -p ACCUM_STEPS 2`.
- **Two thresholds:** `model_card.json` holds `score_threshold` (best F1, for detection and tracking) and
  `count_threshold` (smallest counting error on minival images without crowd regions, for the crowd metrics).
  Results are also split into images with and without crowd regions (`crowd_breakdown_*.csv`).
- **Pipeline integration before training ends:** every time minival AP50 improves, `detector.torchscript.pt` and an
  interim `model_card.json` are refreshed in the run folder.

## 3. Ablations

Change **one thing per run**, keep the same seed and budget, and compare on **minival** in
`03_results_analysis.ipynb`. Test scores are reported, never used to choose. A reduced budget is enough to rank the
options: 10,000 training images for 40 epochs, about 1.3–1.5 h per run at the 30 W power limit. `abl_ref` is the matching
reference.

| run | extra parameters (`-p NAME VALUE`) | question |
|---|---|---|
| `abl_ref` | none | reference for the rows below |
| `abl_no_mosaic` | `MOSAIC_PROB 0` | does mosaic help a from-scratch model? |
| `abl_center_reg` | `BETA 0.01` | TTFNet's Gaussian-area box regression vs centre-only regression |
| `abl_w050` | `WIDTH 0.5` | how much accuracy does a 1.1 M-parameter model lose? |
| `abl_w100` | `WIDTH 1.0 BATCH_SIZE 16 ACCUM_STEPS 2` | does a 4.3 M-parameter model gain enough to be worth it? |
| `abl_size512` | `TRAIN_SIZE 512 TEST_SIZE 512` | lower resolution: faster, but small people? |
| `abl_lr2e3` | `LR 0.002` | the LR range test points higher than the default 1e-3 |
| `abl_more_data` | `DATA_DIR data/coco_persons_2` | more training data: re-run notebook 01 with `MIN_PERSONS 2` and `OUT_DIR data/coco_persons_2` (minival/test stay at ≥ 4 people, so scores are comparable) |

For example:

```bash
papermill notebooks/02_train_detector.ipynb runs/detector/notebooks/abl_no_mosaic.ipynb \
  -p EXP_NAME abl_no_mosaic -p EPOCHS 40 -p TRAIN_SUBSET 10000 -p MOSAIC_PROB 0 \
  -p RUN_SANITY_CHECKS False -p RUN_LR_FINDER False
```

Some questions need no extra training:

- **EMA vs no EMA:** every run logs `AP50` (EMA weights) and `AP50_raw` in `metrics.csv`.
- **Input size at test time:** every run sweeps 512/640/800/960 px on minival (`input_size_sweep_minival.csv`).
- **Box NMS:** copy a finished run folder, then re-evaluate it with NMS. With `RESUME True` on a finished run the
  training loop is skipped and only the evaluation runs. The exported model never applies NMS; if NMS wins, add it
  to `detect()`.

  ```bash
  cp -r runs/detector/abl_ref runs/detector/abl_ref_nms07
  papermill notebooks/02_train_detector.ipynb runs/detector/notebooks/abl_ref_nms07.ipynb -p EXP_NAME abl_ref_nms07 \
    -p EPOCHS 40 -p TRAIN_SUBSET 10000 -p RESUME True -p NMS_IOU 0.7 -p RUN_SANITY_CHECKS False -p RUN_LR_FINDER False
  ```

## Running on Kaggle

Kaggle's free tier can run the whole thing:

- a T4 GPU with 16 GB;
- sessions of up to 12 h that keep running after you close the browser;
- about 30 GPU hours per week per account.

Steps:

1. **Data:** create a Kaggle notebook from `01_data_preparation.ipynb`, turn on *Internet* in the settings, and run it
   with **Save Version → Save & Run All**. It downloads COCO itself (fast on Kaggle's network). Its output becomes the
   dataset.
2. **Training:** create a notebook from `02_train_detector.ipynb` with the **GPU T4** accelerator. Add the output of
   step 1 as input (*Add Input → Your Work → Notebooks*) and run it with **Save & Run All**. The notebook finds the
   dataset under `/kaggle/input` by itself and writes the run to `/kaggle/working/runs/detector/<EXP_NAME>`.
3. **Results:** download that run folder from the version's *Output* tab into `runs/detector/` on your machine. Then
   use notebook 03 and the pipeline as usual.

Points to know:

- **Pick the T4, not the P100.** Kaggle's current PyTorch no longer supports the P100. On the T4 the notebook uses
  fp16 mixed precision automatically.
- **Check the speed.** Kaggle gives the GPU only 4 CPU cores, so data loading can be the limit. After the first epoch
  the notebook prints img/s and the estimated total time. If that exceeds the 12-hour limit, lower `EPOCHS`. You can
  also resume in a new session: copy the previous run folder into `/kaggle/working/runs/detector/` and set
  `RESUME = True`.
- **Use everyone's quota.** Ablations can run in parallel from the three team members' accounts, each with its own
  weekly GPU quota.

## Outputs of a run (`runs/detector/<EXP_NAME>/`)

| file | content |
|---|---|
| `config.json`, `env.json` | every parameter; library versions, GPU, git commit |
| `metrics.csv`, `curves.png` | one row per epoch: losses, LR, speed, minival AP50 / MR⁻² (EMA and raw) |
| `best.pt`, `last.pt` | best EMA weights (selected on minival); full state for resuming |
| `detector.torchscript.pt`, `detector.onnx` | exported model (normalisation + network + decoding) |
| `model_card.json` | input/output contract, score threshold, metrics, speed |
| `eval_{minival,test}.npz`, `pr_*.csv`, `input_size_sweep_minival.csv` | detailed evaluation used by notebook 03 |
| `summary.json` | one row of the comparison table |

Notebook 03 writes its own figures and tables to `runs/analysis/` and leaves the run folders unchanged.

## Using the detector in the pipeline

The pipeline needs only `detector.torchscript.pt` and `model_card.json`, not the notebook code. The reference
implementation of the interface agreed in `docs/TASKS.md` is in section 3 of `03_results_analysis.ipynb`:

```python
detector, card = load_detector(Path("runs/detector/baseline"))
boxes, scores = detect(frame_bgr, detector, card)   # boxes: (N, 4) x1, y1, x2, y2 in frame pixels
feet = foot_points(boxes)                           # bottom-centre of each box
```

## Experiment practices built in

- **Reproducibility:** fixed seeds (Python, NumPy, PyTorch, DataLoader workers). Every run saves its full
  configuration, library versions, GPU and git commit.
- **Clean evaluation:** decisions use minival only; test is evaluated once per run. Train/minival images that
  near-duplicate a held-out image are removed (difference hashing).
- **Data checks:** exploration that drives the design (stride, target shape, input size). Augmented samples and their
  targets are plotted before training.
- **Sanity checks before long runs:** target round-trip, expected initial loss, overfitting a small set, LR range test.
- **Training hygiene:** warm-up + cosine LR, AdamW without weight decay on norms and biases, mixed precision,
  gradient clipping, EMA, per-epoch logging, best-checkpoint selection and exact resume.
- **Honest metrics:** the pedestrian-detection protocol (AP50 and MR⁻² with crowd regions ignored), plus counting
  error, which is what the crowd metrics depend on. The evaluation code is checked against an independent reference.
- **Verified exports:** TorchScript and ONNX outputs are compared with the PyTorch model on real images.
