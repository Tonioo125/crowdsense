from pathlib import Path

import numpy as np
import pytest

from crowdsense.geometry import (
    Homography,
    foot_points,
    load_camera,
    points_in_polygon,
    polygon_area,
)

ROOT = Path(__file__).resolve().parents[1]


def test_homography_recovers_known_mapping():
    H_true = np.array([[0.01, 0.002, -1.0], [0.0005, 0.03, -2.0], [0.0001, 0.001, 1.0]])
    img = np.array([[100, 200], [900, 210], [800, 700], [150, 650], [500, 400], [300, 600]],
                   float)
    homog = np.c_[img, np.ones(len(img))] @ H_true.T
    world = homog[:, :2] / homog[:, 2:]
    H = Homography.from_points(img, world)
    assert H.reprojection_error(img, world) < 1e-9
    np.testing.assert_allclose(H.to_image(H.to_world(img)), img, atol=1e-6)


def test_homography_needs_four_points():
    with pytest.raises(ValueError):
        Homography.from_points([[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 0], [1, 1]])


def test_polygon_area_and_containment():
    sq = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], float)
    assert polygon_area(sq) == pytest.approx(12.0)
    mask = points_in_polygon([[1, 1], [5, 1], [3.9, 2.9], [-0.1, 1]], sq)
    assert mask.tolist() == [True, False, True, False]


def test_foot_points():
    np.testing.assert_allclose(foot_points([[10, 20, 30, 100]]), [[20, 100]])
    assert foot_points(np.zeros((0, 4))).shape == (0, 2)


def test_example_camera_loads():
    cam = load_camera(ROOT / "configs/cameras/example.yaml")
    assert [z.name for z in cam.zones] == ["concourse", "gate"]
    assert cam.zones[0].area_m2 == pytest.approx(42.0)
    # calibration corners map to their world coordinates
    np.testing.assert_allclose(cam.homography.to_world([[420, 980]]), [[0, 0]], atol=1e-6)


def test_camera_roundtrip(tmp_path):
    cam = load_camera(ROOT / "configs/cameras/example.yaml")
    cam.save(tmp_path / "c.yaml")
    again = load_camera(tmp_path / "c.yaml")
    np.testing.assert_allclose(again.homography.H, cam.homography.H, rtol=1e-6, atol=1e-9)
    assert again.zones[1].overrides == cam.zones[1].overrides
