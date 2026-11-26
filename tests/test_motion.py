import numpy as np
import pytest

from crowdsense.motion import Motion, MotionThresholds, SpeedEstimator


def simulate(speed_mps: float, fps: float = 25, seconds: float = 3, noise: float = 0.0):
    est = SpeedEstimator(window_s=1.0, ema_alpha=0.4)
    rng = np.random.default_rng(0)
    out = {}
    for i in range(int(fps * seconds)):
        t = i / fps
        p = np.array([[speed_mps * t, 0.0]]) + rng.normal(0, noise, (1, 2))
        out = est.update(t, [7], p)
    return est, out[7]


@pytest.mark.parametrize("v", [0.0, 1.3, 3.0])
def test_constant_speed_is_recovered(v):
    _, s = simulate(v)
    assert s == pytest.approx(v, abs=0.05)


def test_jitter_on_standing_person_stays_standing():
    est, s = simulate(0.0, noise=0.03)  # ~3 cm of box wobble
    assert est.thresholds.classify(s) is Motion.STANDING


def test_classify_thresholds():
    th = MotionThresholds(walking=0.3, running=2.2)
    assert th.classify(0.1) is Motion.STANDING
    assert th.classify(1.3) is Motion.WALKING
    assert th.classify(3.0) is Motion.RUNNING


def test_stale_tracks_are_pruned():
    est = SpeedEstimator(stale_s=1.0)
    est.update(0.0, [1], [[0, 0]])
    est.update(5.0, [2], [[0, 0]])
    assert 1 not in est._hist
