import numpy as np
import pytest

from crowdsense.geometry import CameraConfig, PinholeCamera, Zone
from crowdsense.metrics import Settings
from crowdsense.pipeline import CrowdSense


def camera(size=(1920, 1080)):
    cam = PinholeCamera(size, 4.0, np.radians(20))
    return CameraConfig("test", cam.homography(), [Zone("floor", [[-6, 2], [6, 2], [6, 20], [-6, 20]])], 25.0,
                        size, model=cam)


def test_resized_camera_maps_the_same_floor():
    full, half = camera(), camera().resized((960, 540))
    pts = np.array([[960.0, 900.0], [300.0, 700.0], [1500.0, 1000.0]])
    assert np.allclose(full.homography.to_world(pts), half.homography.to_world(pts / 2), atol=1e-6)
    assert half.model.horizon_v == pytest.approx(full.model.horizon_v / 2)
    assert camera().resized((1920, 1080)) is not None
    with pytest.raises(ValueError):
        full.resized((1000, 1000))                       # another aspect ratio: cropped, not resized


def test_measure_with_known_tracks_matches_step():
    """The tracker reports people from their second frame, then step and measure see the same people."""
    cam = camera()
    boxes = np.array([[900, 500, 960, 700], [1000, 520, 1060, 720], [1300, 600, 1370, 830]], float)
    a, b = CrowdSense(cam, Settings()), CrowdSense(cam, Settings())
    for k in range(30):                                   # long enough for the smoothing to settle
        shift = np.array([1.0 * k, 0, 1.0 * k, 0])
        ra = a.step(k / 25, boxes + shift, np.full(3, 0.9))
        rb = b.measure(k / 25, [1, 2, 3], boxes + shift)
    assert len(rb.people) == 3 and len(ra.people) == 3
    assert ra.zones["floor"].count == rb.zones["floor"].count == 3
    assert ra.zones["floor"].density == pytest.approx(rb.zones["floor"].density, rel=0.05)
