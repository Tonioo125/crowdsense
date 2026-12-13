import numpy as np
import pytest

from crowdsense.evaluation import average_precision, clear_mot, count_errors, macro_f1


def box(x, y=100, w=40, h=100):
    return [x, y, x + w, y + h]


def test_average_precision_perfect_and_with_false_positive():
    gt = np.array([box(0), box(100)])
    perfect = average_precision([(gt.copy(), np.array([0.9, 0.8]), gt, None)])
    assert perfect["AP"] == pytest.approx(1.0)
    # a confident false positive first: precision 1/2 at recall 1/2, then 2/3 at recall 1; the interpolated
    # curve takes the best precision at any higher recall, so 2/3 over the whole range
    dets = np.array([box(300), box(0), box(100)])
    ap = average_precision([(dets, np.array([0.95, 0.9, 0.8]), gt, None)])["AP"]
    assert ap == pytest.approx(2 / 3)
    # a false positive last does not lower AP: recall 1 is reached at precision 1
    late = average_precision([(dets, np.array([0.5, 0.9, 0.8]), gt, None)])["AP"]
    assert late == pytest.approx(1.0)
    # the same false positive on an ignored annotation does not count
    ign = average_precision([(dets, np.array([0.95, 0.9, 0.8]), gt, np.array([box(300)]))])["AP"]
    assert ign == pytest.approx(1.0)


def test_clear_mot_counts_identity_switches():
    gt_ids, gt = np.array([1, 2]), np.array([box(0), box(200)])
    frames = [(gt_ids, gt, np.array([7, 8]), gt), (gt_ids, gt, np.array([7, 8]), gt),
              (gt_ids, gt, np.array([8, 7]), gt[::-1])]          # same boxes, ids swapped: no switch
    r = clear_mot([(*f, None) for f in frames])
    assert (r["MOTA"], r["IDSW"]) == (1.0, 0)
    frames.append((gt_ids, gt, np.array([9, 8]), gt))            # person 1 gets a new track id: one switch
    r = clear_mot([(*f, None) for f in frames])
    assert r["IDSW"] == 1 and r["MOTA"] == pytest.approx(1 - 1 / 8)


def test_clear_mot_misses_and_false_positives():
    r = clear_mot([(np.array([1]), np.array([box(0)]), np.array([5]), np.array([box(500)]), None)])
    assert (r["FN"], r["FP"], r["MOTA"]) == (1, 1, -1.0)
    # a track on an ignored annotation (e.g. a reflection) is not a false positive
    r = clear_mot([(np.array([1]), np.array([box(0)]), np.array([5, 6]), np.array([box(0), box(500)]),
                    np.array([box(500)]))])
    assert (r["FN"], r["FP"], r["MOTA"]) == (0, 0, 1.0)


def test_empty_frames():
    empty = np.zeros((0, 4))
    assert average_precision([(empty, np.zeros(0), empty, None)])["AP"] == 0.0
    r = clear_mot([(np.zeros(0, int), empty, np.zeros(0, int), empty, None)])
    assert (r["FP"], r["FN"], r["IDSW"]) == (0, 0, 0)


def test_count_errors_and_macro_f1():
    c = count_errors([8, 10], [10, 10])
    assert (c["MAE"], c["bias"]) == (1.0, -1.0)
    m = macro_f1(["OK", "OK", "BUSY", "BUSY"], ["OK", "BUSY", "BUSY", "BUSY"])
    assert m["per_class"]["OK"] == pytest.approx(2 / 3)
    assert m["per_class"]["BUSY"] == pytest.approx(0.8)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
