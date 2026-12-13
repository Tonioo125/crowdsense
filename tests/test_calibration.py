import numpy as np
import pytest

from crowdsense.geometry import PinholeCamera, estimate_camera_from_people


def synthetic_people(cam, n=600, hidden=0.0, seed=0):
    """Boxes of people standing on the floor in front of ``cam``; a share ``hidden`` has its legs hidden (the box
    ends 20-50 % of the height above the feet), as in a crowd."""
    rng = np.random.default_rng(seed)
    hom = cam.homography()
    xy = np.c_[rng.uniform(-6, 6, n), rng.uniform(3, 25, n)]
    height = rng.normal(1.70, 0.07, n)
    feet = hom.to_image(xy)
    heads = np.array([cam.homography(z).to_image(p[None])[0] for p, z in zip(xy, height)])
    bh = feet[:, 1] - heads[:, 1]
    bottom = feet[:, 1] - np.where(rng.random(n) < hidden, rng.uniform(0.2, 0.5, n), 0.0) * bh
    w = bh / 2.6
    boxes = np.c_[feet[:, 0] - w / 2, heads[:, 1], feet[:, 0] + w / 2, bottom] + rng.normal(0, 1.0, (n, 4))
    inside = (boxes[:, 0] > 0) & (boxes[:, 2] < cam.image_size[0]) & (boxes[:, 1] > 5) & (boxes[:, 3] < cam.image_size[1] - 5)
    return boxes[inside]


@pytest.mark.parametrize("height, tilt", [(4.0, 15.0), (8.0, 35.0)])
def test_camera_from_visible_people(height, tilt):
    cam = PinholeCamera((1920, 1080), height, np.radians(tilt))
    est, err, n = estimate_camera_from_people(synthetic_people(cam), (1920, 1080))
    assert est.height_m == pytest.approx(height, rel=0.05)
    assert np.degrees(est.tilt_rad) == pytest.approx(tilt, abs=1.0)
    assert err < 0.05 and n > 100


def test_hidden_legs_do_not_bend_the_fit():
    cam = PinholeCamera((1920, 1080), 5.0, np.radians(10))
    boxes = synthetic_people(cam, 1500, hidden=0.4)
    plain, _, _ = estimate_camera_from_people(boxes, (1920, 1080), occluded=0)
    robust, _, n = estimate_camera_from_people(boxes, (1920, 1080))
    # distance between two floor points 20 m away, 1 m apart: true vs estimated
    far = cam.homography().to_image([[0, 20], [1, 20]])
    true = 1.0
    d = lambda c: float(np.linalg.norm(np.diff(c.homography().to_world(far), axis=0)))
    assert abs(d(robust) / true - 1) < 0.10
    assert abs(d(plain) / true - 1) > 2 * abs(d(robust) / true - 1)
    assert np.degrees(robust.tilt_rad) == pytest.approx(10, abs=1.5)
