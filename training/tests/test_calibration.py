"""Backlog P3-05. Registry T-015. Calibration and the reject threshold on synthetic logits."""

from itertools import pairwise

import numpy as np
import pytest

from roshni_train.calibration import (
    ThresholdPoint,
    calibrate,
    choose_threshold,
    expected_calibration_error,
    fit_temperature,
    softmax,
    threshold_curve,
)


def synthetic(
    n: int, classes: int, scale: float, seed: int, accuracy: float = 0.9
) -> tuple[np.ndarray, np.ndarray]:
    """Logits where the true class wins with about `accuracy`, overconfident by `scale`."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, classes, n)
    logits = rng.normal(0, 1, (n, classes))
    correct = rng.random(n) < accuracy
    logits[np.arange(n), labels] += np.where(correct, 4.0, -1.0)
    return logits * scale, labels


def test_softmax_rows_sum_to_one() -> None:
    p = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p[1].tolist() == [1 / 3, 1 / 3, 1 / 3]


def test_temperature_reduces_overconfidence() -> None:
    logits, labels = synthetic(2000, 5, scale=4.0, seed=1)
    t = fit_temperature(logits, labels)
    assert t > 1.5
    before = expected_calibration_error(softmax(logits), labels)
    after = expected_calibration_error(softmax(logits, t), labels)
    assert after < before


def test_temperature_scales_with_the_logits() -> None:
    logits, labels = synthetic(3000, 5, scale=1.0, seed=2)
    base = fit_temperature(logits, labels)
    doubled = fit_temperature(logits * 2.0, labels)
    assert abs(doubled - 2.0 * base) < 0.15 * doubled


def test_perfect_validation_set_does_not_collapse_temperature() -> None:
    rng = np.random.default_rng(11)
    labels = rng.integers(0, 4, 300)
    logits = rng.normal(0, 1, (300, 4))
    logits[np.arange(300), labels] += 5.0
    assert fit_temperature(logits, labels) >= 0.5


def test_curve_reports_known_and_unknown_separately() -> None:
    known, labels = synthetic(1000, 5, scale=2.0, seed=3)
    unknown = np.random.default_rng(4).normal(0, 0.5, (500, 5))
    curve = threshold_curve(
        softmax(known), labels, softmax(unknown), thresholds=np.array([0.3, 0.6, 0.9])
    )
    assert [p.threshold for p in curve] == [0.3, 0.6, 0.9]
    for earlier, later in pairwise(curve):
        assert later.unknown_rejected >= earlier.unknown_rejected
        assert later.known_rejected >= earlier.known_rejected
        assert later.known_accuracy <= earlier.known_accuracy
    assert all(0.0 <= p.known_accuracy <= 1.0 for p in curve)


def test_choose_lowest_threshold_that_rejects_enough() -> None:
    known, labels = synthetic(1000, 5, scale=2.0, seed=5)
    unknown = np.random.default_rng(6).normal(0, 0.5, (500, 5))
    curve = threshold_curve(softmax(known), labels, softmax(unknown))
    chosen = choose_threshold(curve, 0.9)
    assert chosen is not None
    assert chosen.unknown_rejected >= 0.9
    lower = [p for p in curve if p.threshold < chosen.threshold]
    assert all(p.unknown_rejected < 0.9 for p in lower)


def test_no_threshold_when_unknowns_look_confident() -> None:
    known, labels = synthetic(200, 5, scale=2.0, seed=7)
    unknown, _ = synthetic(200, 5, scale=6.0, seed=8)
    curve = threshold_curve(softmax(known), labels, softmax(unknown))
    assert choose_threshold(curve, 0.99) is None


def test_full_report_is_serialisable() -> None:
    known, labels = synthetic(800, 4, scale=3.0, seed=9)
    unknown = np.random.default_rng(10).normal(0, 0.7, (300, 4))
    report = calibrate(known, labels, unknown, min_unknown_rejected=0.8)
    d = report.as_dict()
    assert set(d) == {
        "temperature",
        "ece_before",
        "ece_after",
        "min_unknown_rejected",
        "chosen",
        "high",
        "curve",
    }
    assert float(str(d["ece_after"])) <= float(str(d["ece_before"]))
    assert isinstance(d["curve"], list) and len(d["curve"]) == 50


# High threshold for plain speech, P4-05. Registry T-015.


def point(t: float, precision: float, unknown: float) -> ThresholdPoint:
    return ThresholdPoint(t, 0.9, 0.0, unknown, precision)


def test_high_is_lowest_cut_meeting_both_numbers() -> None:
    from roshni_train.calibration import choose_high

    curve = [
        point(0.6, 0.9, 0.9),
        point(0.7, 0.96, 0.92),
        point(0.8, 0.97, 0.96),
        point(0.9, 1.0, 1.0),
    ]
    assert choose_high(curve, curve[0]) == curve[2]


def test_high_never_below_reject_and_none_without_reject() -> None:
    from roshni_train.calibration import choose_high

    curve = [point(0.6, 1.0, 1.0), point(0.8, 1.0, 1.0)]
    assert choose_high(curve, curve[1]) == curve[1]
    assert choose_high(curve, None) is None


def test_high_none_when_no_cut_is_good_enough() -> None:
    from roshni_train.calibration import choose_high

    curve = [point(0.6, 0.9, 0.99), point(0.9, 0.99, 0.5)]
    assert choose_high(curve, curve[0]) is None


def test_curve_reports_precision_of_accepted() -> None:
    known = np.array([[0.95, 0.05], [0.9, 0.1], [0.55, 0.45]])
    labels = np.array([0, 1, 0])
    unknown = np.array([[0.5, 0.5]])
    at_08 = threshold_curve(known, labels, unknown, np.array([0.8]))[0]
    assert at_08.accepted_precision == 0.5


def test_held_out_measures_the_chosen_cut_on_new_data() -> None:
    from roshni_train.calibration import held_out

    known, labels = synthetic(600, 3, scale=3.0, seed=1)
    unknown = np.random.default_rng(2).normal(0, 0.7, (300, 3))
    report = calibrate(known, labels, unknown, min_unknown_rejected=0.8)
    test, test_labels = synthetic(300, 3, scale=3.0, seed=3)
    out = held_out(report, test, test_labels, np.random.default_rng(4).normal(0, 0.7, (200, 3)))
    assert out["test_count"] == 300
    chosen = out["chosen"]
    assert isinstance(chosen, dict)
    assert report.chosen is not None
    assert chosen["threshold"] == report.chosen.threshold
    assert 0.6 < chosen["unknown_rejected"] <= 1.0


def test_held_out_without_test_rows_is_empty() -> None:
    from roshni_train.calibration import held_out

    known, labels = synthetic(200, 3, scale=3.0, seed=1)
    report = calibrate(known, labels, np.zeros((50, 3)), min_unknown_rejected=0.5)
    out = held_out(report, np.zeros((0, 3)), np.zeros((0,), dtype=np.int64), np.zeros((5, 3)))
    assert out["chosen"] is None


def test_reject_class_answers_count_as_refusals() -> None:
    known = np.array([[0.9, 0.05, 0.05], [0.1, 0.85, 0.05], [0.05, 0.05, 0.9], [0.05, 0.05, 0.9]])
    labels = np.array([0, 1, 1, 2])
    unknown = np.array([[0.05, 0.05, 0.9], [0.95, 0.03, 0.02]])
    plain = threshold_curve(known, labels, unknown, np.array([0.8]))[0]
    with_reject = threshold_curve(known, labels, unknown, np.array([0.8]), reject_index=2)[0]
    assert plain.unknown_rejected == 0.0
    assert with_reject.unknown_rejected == 0.5
    assert with_reject.known_accuracy == pytest.approx(2 / 3)
    assert with_reject.known_rejected == pytest.approx(1 / 3)
    assert with_reject.accepted_precision == 1.0
