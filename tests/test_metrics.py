import numpy as np
import pytest

from crowdsense.metrics import Level, MetricSmoother, Settings, compute_metrics
from crowdsense.motion import Motion


def grid(n_side: int, spacing: float) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(n_side) * spacing, np.arange(n_side) * spacing)
    return np.c_[xs.ravel(), ys.ravel()]


def test_empty_zone_is_ok():
    m = compute_metrics("z", 50.0, np.zeros((0, 2)), [], Settings())
    assert (m.count, m.density, m.proximity, m.occupancy, m.level) == (0, 0, 0, 0, Level.OK)


def test_sparse_standing_crowd_is_ok():
    pts = grid(3, 3.0)  # 9 people, 3 m apart
    m = compute_metrics("z", 100.0, pts, [Motion.STANDING] * 9, Settings())
    assert m.density == pytest.approx(0.09)
    assert m.proximity == 0.0
    assert m.level is Level.OK


def test_packed_crowd_is_critical_on_density():
    pts = grid(10, 0.45)  # 100 people, 45 cm apart, in 20 m²
    m = compute_metrics("z", 20.0, pts, [Motion.STANDING] * 100, Settings())
    assert m.density == pytest.approx(5.0)
    assert m.proximity == 1.0
    assert m.level is Level.CRITICAL
    assert "density" in m.drivers


def test_running_needs_more_space_than_standing():
    pts = grid(4, 1.0)  # 16 people 1 m apart in 40 m²
    s = Settings()
    stand = compute_metrics("z", 40.0, pts, [Motion.STANDING] * 16, s)
    run = compute_metrics("z", 40.0, pts, [Motion.RUNNING] * 16, s)
    assert stand.density == run.density
    assert run.occupancy > stand.occupancy
    assert run.proximity > stand.proximity
    assert run.level > stand.level


def test_zone_overrides_tighten_levels():
    pts = grid(4, 1.0)
    base = Settings()
    strict = base.for_zone({"levels": {"density": [0.1, 0.2, 0.3]}})
    assert compute_metrics("z", 40.0, pts, [Motion.STANDING] * 16, strict).level is Level.CRITICAL
    assert base.raw["levels"]["density"] == [1.5, 3.0, 4.5]  # base unchanged


def test_min_people_guard():
    pts = np.array([[0, 0], [0.2, 0]])
    m = compute_metrics("z", 0.5, pts, [Motion.STANDING] * 2, Settings())
    assert m.level is Level.OK


def test_smoother_damps_spikes():
    s = Settings()
    sm = MetricSmoother(alpha=0.3)
    calm = compute_metrics("z", 100.0, grid(3, 3.0), [Motion.STANDING] * 9, s)
    spike = compute_metrics("z", 20.0, grid(10, 0.45), [Motion.STANDING] * 100, s)
    sm(calm, s)
    out = sm(spike, s)
    assert out.density < spike.density


def test_settings_load_merges(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("levels:\n  density: [1, 2, 3]\n")
    s = Settings.load(p)
    assert s.raw["levels"]["density"] == [1, 2, 3]
    assert s.raw["levels"]["proximity"] == [0.3, 0.5, 0.7]
