# Pembagian Tugas CrowdSense (3 minggu)

Tim: **A** = Antonio · **B** = Theo · **C** = Justin

## Batasan

- **Tanpa YOLO** dan **tanpa weights pretrained**. Detector dan tracker ditulis sendiri.
- Detector: model ala CenterNet di PyTorch (heatmap titik pusat orang + lebar/tinggi box), dilatih dari nol.
  - **Cadangan:** kalau sampai hari ke-6 model belum bisa overfit 50 gambar, pindah ke
    `torchvision.models.detection.fcos_resnet50_fpn(weights=None, weights_backbone=None)`.
- Tracker: Kalman filter + Hungarian, logika dua tahap ala ByteTrack.
- Dependency: hapus `ultralytics`, tambahkan `torch`, `torchvision`, `scipy`.
- Scope yang dipotong: merge 3 dataset (cukup CrowdHuman), WorldExpo'10, HOTA/IDF1 lengkap.
  Edge deployment (ONNX) hanya kalau masih ada waktu.

## Interface yang disepakati (hari 1)

- [ ] Detector: `detect(frame: np.ndarray) -> (boxes, scores)` dengan `boxes` berbentuk `(N, 4)`
      format `xyxy` dalam piksel, dan `scores` berbentuk `(N,)` bernilai `[0, 1]`
- [ ] Tracker: `update(boxes, scores) -> (track_ids, boxes)`
- [ ] Format checkpoint detector (`state_dict` + config model)
- [ ] Signature `geometry.py`, `motion.py`, `metrics.py` mengikuti test di `tests/`

---

## A: Detector

**Minggu 1**
- [ ] Pastikan akses GPU (lokal / kampus / Colab / Kaggle) di **hari 1**
- [ ] Download CrowdHuman dan buat loader full-body box (`.odgt`) dengan satu kelas `person`
- [ ] Augmentasi: flip, scale, random crop
- [ ] Target heatmap Gaussian + ukuran box + offset (stride 4)
- [ ] Model: backbone CNN kecil (dari nol) + upsampling + head (heatmap, wh, offset)
- [ ] Loss: focal loss (heatmap) + L1 (wh, offset)
- [ ] Decode: max-pool 3×3 + top-K, lalu jadi box
- [ ] **Uji overfit 50 gambar** (paling lambat hari ke-6)
- [ ] Mulai run training penuh (paling lambat hari ke-7)

**Minggu 2**
- [ ] Skrip evaluasi mAP50 (`pycocotools`)
- [ ] Kirim checkpoint sementara ke C (pertengahan minggu)
- [ ] **Serahkan `best.pt` final + mAP50 di akhir minggu 2**

**Minggu 3**
- [ ] Ablation kecil: resolusi input atau ukuran backbone
- [ ] Tulis bagian laporan: Dataset & Model Detector

## B: Geometri, Motion, Tracker, Kalibrasi

**Minggu 1**
- [ ] `src/crowdsense/geometry.py`, lolos `tests/test_geometry.py`
- [ ] `src/crowdsense/motion.py`, lolos `tests/test_motion.py`
- [ ] `src/crowdsense/tracker.py`: Kalman filter + Hungarian (IoU), dua tahap skor tinggi/rendah
- [ ] Unit test untuk tracker

**Minggu 2**
- [ ] Uji tracker di MOT20/HT21 memakai box GT (hitung ID switch)
- [ ] `scripts/calibrate.py` + mode `--check` (target error jarak ≤ ±10%)
- [ ] Kalibrasi 1–2 kamera/video yang dipakai untuk demo
- [ ] Rekam 2–3 jalan kaki dengan jarak/waktu terukur dan cek error kecepatan (target ≤ 0.2 m/s)

**Minggu 3**
- [ ] Bantu C tuning dan debugging integrasi
- [ ] Tulis bagian laporan: Tracking, Kecepatan & Kalibrasi

## C: Metrik, Pipeline, Evaluasi (integrator)

**Minggu 1**
- [ ] `src/crowdsense/metrics.py`, lolos `tests/test_metrics.py`
- [ ] `src/crowdsense/pipeline.py` (`crowdsense-run`) dengan interface detector yang bisa ditukar
- [ ] Detector sementara: box GT MOT20/HT21 sebagai deteksi palsu

**Minggu 2**
- [ ] Pipeline end-to-end: video → detector → tracker → geometry → motion → metrics
- [ ] Output: video overlay (`--output`) + CSV per frame (`--log`)
- [ ] Pasang checkpoint sementara dari A
- [ ] Siapkan dan labeli 3–5 klip pendek (OK / BUSY / CROWDED / CRITICAL)

**Minggu 3**
- [ ] Pasang `best.pt` final dari A
- [ ] Tuning threshold di `configs/settings.yaml`
- [ ] Hitung Macro-F1: deteksi GT vs detector kita (target ≥ 0.8 dengan deteksi GT)
- [ ] Rekam demo video
- [ ] Tulis bagian Metrik & Evaluasi, lalu satukan laporan akhir

## Bersama

- [ ] Satu branch per orang, PR ke `master`, `pytest` harus hijau sebelum merge
- [ ] Sync singkat 2–3× per minggu

## Checkpoint

| Kapan | Harus sudah ada |
|---|---|
| Hari 1 | Interface disepakati, akses GPU siap |
| Hari 6 | Detector bisa overfit 50 gambar (kalau belum: pindah ke FCOS) |
| Akhir minggu 1 | Semua `pytest` hijau, training penuh sudah berjalan |
| Akhir minggu 2 | Pipeline jalan end-to-end, `best.pt` final diserahkan |
| Akhir minggu 3 | Hasil evaluasi, demo video, laporan selesai. **Minggu 3 tidak ada fitur baru.** |

## Target realistis

| Komponen | Target |
|---|---|
| Detector (dari nol, CrowdHuman) | mAP50 ≈ 0.3–0.5 |
| Error jarak kalibrasi | ≤ ±10% |
| Error kecepatan | ≤ 0.2 m/s |
| Level kepadatan (deteksi GT) | Macro-F1 ≥ 0.8 |
