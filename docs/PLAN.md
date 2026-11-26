# CrowdSense roadmap

16 weeks. Some phases overlap on purpose.

| Phase | Weeks | Main work | Done when |
|---|---|---|---|
| 0. Setup | 1 | Repo and scaffold | ✓ Done |
| 1. Literature + data | 1–3 | Merge CrowdHuman, NWPU-Crowd and COCO person into one person class, then audit it | ≥ 15k images, one box per person |
| 2. Detector | 3–7 | Train YOLO26n from scratch and compare it with YOLO11n and smaller widths | mAP50 ≥ 0.6 |
| 3. Tracking + speed | 6–8 | Compare ByteTrack with BoT-SORT on HT21/MOT20, and check speeds against walks you measure yourself | Speed error ≤ 0.2 m/s |
| 4. Zones + calibration | 7–9 | Support several zones per camera, each with its own thresholds | Distance error ≤ ±10% |
| 5. Crowd metrics | 9–11 | Label your own clips, tune thresholds, test on new cameras and on WorldExpo'10 | Macro-F1 ≥ 0.8 |
| 6. Edge deployment | 11–13 | ONNX and INT8 export, benchmark on the device | ≥ 15 FPS |
| 7. Ablations + writing | 13–16 | Experiments, figures, paper, demo video | Draft complete |

## Where each phase lands in the code

- **Phase 1**: `scripts/download_dataset.py` and `scripts/audit_dataset.py`. Still to write: a
  `merge_datasets.py` that converts CrowdHuman (full-body boxes from `.odgt`), NWPU-Crowd
  (box annotations) and COCO `person` into YOLO format, then de-duplicates. The audit
  already checks the ≥15k target, cross-split leaks and class count.
- **Phase 2**: `scripts/train.py` + `configs/train.yaml`. Switch models with
  `--model yolo11n.yaml --name scratch-yolo11n`. For smaller widths, copy the model YAML and
  lower `width_multiple` / `scales`.
- **Phase 3**: the `--tracker bytetrack.yaml|botsort.yaml` option on `crowdsense-run`;
  speed comes from `motion.SpeedEstimator`. Still to write: an evaluation script for
  HOTA/IDF1 on HT21/MOT20, and a script that compares measured speeds with ground-truth walks.
- **Phase 4**: multiple zones and per-zone `overrides` already work in the camera YAML.
  `calibrate.py --check` reports distance error against held-out measurements.
- **Phase 5**: the pipeline's `--log` writes a per-frame CSV of levels, ready to score
  against your labelled clips (macro-F1 over OK/BUSY/CROWDED/CRITICAL).
- **Phase 6**: `yolo export model=best.pt format=onnx int8=True`; the pipeline accepts
  `.onnx` weights directly.
