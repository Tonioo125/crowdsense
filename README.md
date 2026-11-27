# CrowdSense

Space-aware crowd detection. Instead of counting heads, it checks whether people have enough room for the space they're in and how fast they're moving:

* **Density**: people per m² of walkable floor, measured through a homography so perspective doesn't distort it
* **Proximity**: share of people whose nearest neighbour is inside their personal space
* **Motion**: standing / walking / running from tracked speed. Faster people need more space.
* **Occupancy**: total personal space needed ÷ space available

Each camera can have several zones, each with its own thresholds. A zone's level (OK / BUSY / CROWDED / CRITICAL) is the worst of the three metrics.

See [docs/PLAN.md](docs/PLAN.md) for the roadmap and [docs/TASKS.md](docs/TASKS.md) for the 3-week task split.

## Layout

```
src/crowdsense/   geometry.py · motion.py · metrics.py · pipeline.py
scripts/          download_dataset.py · audit_dataset.py · train.py · calibrate.py
configs/          settings.yaml · train.yaml · cameras/*.yaml
tests/            unit tests for geometry, motion, metrics
data/             datasets (git-ignored)
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[detect,data,dev]"
pytest                         # sanity check

# 1. data
export ROBOFLOW_API_KEY=...
export ROBOFLOW_WORKSPACE=...  # your Roboflow workspace slug
python scripts/download_dataset.py --version 1
python scripts/audit_dataset.py data/crowd-detection

# 2. train a small detector from scratch (no pretrained weights)
python scripts/train.py --config configs/train.yaml --device 0

# 3. calibrate a camera (needs a display)
python scripts/calibrate.py --image frame.jpg --out configs/cameras/lobby.yaml

# 4. run
crowdsense-run --source video.mp4 --camera configs/cameras/lobby.yaml \
  --weights runs/scratch-yolo26n/weights/best.pt --output out.mp4 --log metrics.csv
```

Tune the thresholds in `configs/settings.yaml` for your venue.
