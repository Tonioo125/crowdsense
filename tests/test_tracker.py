import numpy as np

from crowdsense.tracker import KalmanBoxFilter, Tracker, iou_matrix, remove_nested, xyah_to_xyxy, xyxy_to_xyah


def box(cx, cy, w=40, h=100):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def run(tracker, frames):
    return [tracker.update(b, s) for b, s in frames]


def test_iou_and_box_conversions():
    a = np.array([box(50, 50), box(500, 500)])
    iou = iou_matrix(a, a)
    np.testing.assert_allclose(np.diag(iou), 1.0)
    assert iou[0, 1] == 0.0
    np.testing.assert_allclose(xyah_to_xyxy(xyxy_to_xyah(a)), a)
    assert iou_matrix(np.zeros((0, 4)), a).shape == (0, 2)


def test_kalman_follows_constant_velocity():
    kf = KalmanBoxFilter()
    mean, cov = kf.initiate(np.array([100.0, 200.0, 0.4, 100.0]))
    for k in range(1, 30):
        m, c = kf.predict(mean[None], cov[None])
        mean, cov = kf.update(m[0], c[0], np.array([100.0 + 5 * k, 200.0, 0.4, 100.0]))
    m, _ = kf.predict(mean[None], cov[None])
    assert abs(m[0, 0] - (100 + 5 * 30)) < 1.0      # predicts the next position
    assert abs(m[0, 4] - 5.0) < 0.2                   # and the velocity in pixels per frame


def test_walking_person_keeps_one_id():
    tr = Tracker(fps=25)
    outs = run(tr, [([box(100 + 4 * k, 300)], [0.9]) for k in range(50)])
    ids = {int(i) for out_ids, _ in outs for i in out_ids}
    assert ids == {1}
    assert len(outs[0][0]) == 0 and len(outs[1][0]) == 1   # reported from the second frame on (min_hits=2)


def test_people_walking_past_each_other_keep_their_ids():
    tr = Tracker(fps=25)
    history = {}
    for k in range(60):   # two people crossing horizontally, 120 px apart vertically
        ids, boxes = tr.update([box(100 + 6 * k, 300), box(460 - 6 * k, 420)], [0.9, 0.8])
        for i, b in zip(ids, boxes):
            history.setdefault(int(i), []).append(b[1] + 50)   # centre row of the box
    assert len(history) == 2
    for rows in history.values():   # each id stays on its own row
        assert np.ptp(rows) < 5


def test_weak_detection_keeps_a_track_but_does_not_start_one():
    tr = Tracker(fps=25)
    for k in range(10):
        tr.update([box(100 + 3 * k, 300)], [0.9])
    ids, _ = tr.update([box(130, 300), box(600, 300)], [0.2, 0.2])  # partly hidden: low scores
    assert ids.tolist() == [1]                                      # the old track goes on, no new one
    assert tr.det_index.tolist() == [0]


def test_lost_track_is_kept_for_a_while_then_dropped():
    tr = Tracker(fps=10, max_lost_s=1.0)
    for k in range(5):
        tr.update([box(100, 300)], [0.9])
    for _ in range(5):            # hidden for 0.5 s: kept, comes back with the same id
        tr.update(np.zeros((0, 4)), np.zeros(0))
    assert tr.n_lost == 1
    ids, _ = tr.update([box(100, 300)], [0.9])
    assert ids.tolist() == [1]
    for _ in range(15):           # hidden for 1.5 s: dropped
        tr.update(np.zeros((0, 4)), np.zeros(0))
    assert tr.tracks == []
    tr.update([box(100, 300)], [0.9])
    ids, _ = tr.update([box(100, 300)], [0.9])
    assert ids.tolist() == [2]


def test_empty_input():
    ids, boxes = Tracker().update(np.zeros((0, 4)), np.zeros(0))
    assert ids.shape == (0,) and boxes.shape == (0, 4)


def test_remove_nested_drops_a_second_box_on_the_same_person():
    body = [100, 100, 140, 200]               # whole body
    upper = [102, 103, 139, 150]              # upper body of the same person: inside, same head
    behind = [110, 60, 145, 160]              # someone further back: head higher, box only partly inside
    beside = [150, 100, 190, 200]             # the next person
    legs = [102, 150, 139, 200]               # inside but not at the head: kept
    boxes = np.array([body, upper, behind, beside, legs], float)
    keep = remove_nested(boxes, np.array([0.9, 0.6, 0.8, 0.7, 0.5]))
    assert keep.tolist() == [True, False, True, True, True]
    # the weaker box goes, whichever of the two is larger
    keep = remove_nested(boxes[:2], np.array([0.4, 0.9]))
    assert keep.tolist() == [False, True]
    assert remove_nested(np.zeros((0, 4)), np.zeros(0)).shape == (0,)
    assert remove_nested(boxes[:1], np.array([0.5])).tolist() == [True]
