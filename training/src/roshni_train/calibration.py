"""Calibration and the reject threshold. Backlog P3-05.

Softmax scores are not probabilities. Temperature scaling fits one number on held out
known data so that the score behind a tier means something. The reject threshold is
then chosen on a set of items the model never trained on, and the report gives known
set accuracy and unknown rejection rate as two numbers, never one. A second, higher cut
is where an answer is spoken plainly instead of hedged, P4-05.

Pure numpy, so it runs and is tested without a GPU or a model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def softmax(logits: Floats, temperature: float = 1.0) -> Floats:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=1, keepdims=True), dtype=np.float64)


def negative_log_likelihood(logits: Floats, labels: Ints, temperature: float) -> float:
    p = softmax(logits, temperature)
    picked = p[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(picked, 1e-12, 1.0)).mean())


def fit_temperature(
    logits: Floats, labels: Ints, low: float = 0.5, high: float = 20.0, steps: int = 60
) -> float:
    """Golden section search for the temperature that minimises NLL on held out known data.

    The floor of 0.5 matters. A validation set with no mistakes drives the search towards
    zero, which sharpens every score and makes unknown items look confident. Sharpening
    below 0.5 is never what a reject option wants.
    """
    ratio = (np.sqrt(5) - 1) / 2
    a, b = float(low), float(high)
    c = b - ratio * (b - a)
    d = a + ratio * (b - a)
    fc = negative_log_likelihood(logits, labels, c)
    fd = negative_log_likelihood(logits, labels, d)
    for _ in range(steps):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = negative_log_likelihood(logits, labels, c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = negative_log_likelihood(logits, labels, d)
    return float((a + b) / 2)


def expected_calibration_error(probs: Floats, labels: Ints, bins: int = 10) -> float:
    """Mean gap between confidence and accuracy across confidence bins, weighted by bin size."""
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    correct = (predicted == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lo, hi in pairwise(edges):
        mask = (confidence > lo) & (confidence <= hi)
        if not mask.any():
            continue
        error += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())
    return float(error)


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    known_accuracy: float
    """Correct and accepted, over all known items. A rejected known item counts as wrong."""
    known_rejected: float
    """Known items the model refused. Reported so the cost of the threshold is visible."""
    unknown_rejected: float
    """Unknown items the model refused. The safety number."""
    accepted_precision: float = 0.0
    """Of the known items accepted, the share named right. Zero when none are accepted."""


def threshold_curve(
    known_probs: Floats,
    known_labels: Ints,
    unknown_probs: Floats,
    thresholds: Floats | None = None,
    reject_index: int | None = None,
) -> list[ThresholdPoint]:
    """Known accuracy and unknown refusal at each threshold.

    `reject_index` names a trained class that means "not something to name", such as
    other. An answer of that class is a refusal at any score, and known items of that
    class are left out of the known numbers, since refusing them is right.
    """
    if thresholds is None:
        thresholds = np.linspace(0.5, 0.99, 50)
    if reject_index is not None:
        keep = known_labels != reject_index
        known_probs, known_labels = known_probs[keep], known_labels[keep]
    known_conf = known_probs.max(axis=1)
    known_pred = known_probs.argmax(axis=1)
    known_right = known_pred == known_labels
    unknown_conf = unknown_probs.max(axis=1)
    unknown_said_reject = (
        unknown_probs.argmax(axis=1) == reject_index
        if reject_index is not None
        else np.zeros(len(unknown_probs), dtype=bool)
    )
    known_said_reject = (
        known_pred == reject_index if reject_index is not None else np.zeros_like(known_right)
    )
    points = []
    for t in thresholds:
        accepted = (known_conf >= t) & ~known_said_reject
        kept = int(accepted.sum())
        points.append(
            ThresholdPoint(
                threshold=float(t),
                known_accuracy=float((accepted & known_right).mean()),
                known_rejected=float((~accepted).mean()),
                unknown_rejected=float(((unknown_conf < t) | unknown_said_reject).mean()),
                accepted_precision=float((accepted & known_right).sum() / kept) if kept else 0.0,
            )
        )
    return points


def choose_threshold(
    curve: list[ThresholdPoint], min_unknown_rejected: float
) -> ThresholdPoint | None:
    """Lowest threshold that rejects enough unknowns. None if no threshold does."""
    for point in curve:
        if point.unknown_rejected >= min_unknown_rejected:
            return point
    return None


def choose_high(
    curve: list[ThresholdPoint],
    reject: ThresholdPoint | None,
    min_precision: float = 0.95,
    min_unknown_rejected: float = 0.95,
) -> ThresholdPoint | None:
    """Lowest cut at or above the reject threshold where plain speech is earned.

    At least `min_precision` of accepted known items named right and at least
    `min_unknown_rejected` of unknowns refused. None when no cut manages both, and then
    the app hedges every accepted answer. Notes never use it, they have no hedge, D-004.
    """
    if reject is None:
        return None
    for point in curve:
        if point.threshold < reject.threshold or point.accepted_precision == 0.0:
            continue
        if (
            point.accepted_precision >= min_precision
            and point.unknown_rejected >= min_unknown_rejected
        ):
            return point
    return None


@dataclass(frozen=True)
class CalibrationReport:
    temperature: float
    ece_before: float
    ece_after: float
    chosen: ThresholdPoint | None
    min_unknown_rejected: float
    curve: list[ThresholdPoint]
    high: ThresholdPoint | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "temperature": self.temperature,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "min_unknown_rejected": self.min_unknown_rejected,
            "chosen": None if self.chosen is None else asdict(self.chosen),
            "high": None if self.high is None else asdict(self.high),
            "curve": [asdict(p) for p in self.curve],
        }


def calibrate(
    val_logits: Floats,
    val_labels: Ints,
    unknown_logits: Floats,
    min_unknown_rejected: float = 0.9,
    reject_index: int | None = None,
) -> CalibrationReport:
    """Fit on val, choose the threshold against the unknown set, report both numbers."""
    temperature = fit_temperature(val_logits, val_labels)
    before = expected_calibration_error(softmax(val_logits), val_labels)
    after = expected_calibration_error(softmax(val_logits, temperature), val_labels)
    curve = threshold_curve(
        softmax(val_logits, temperature),
        val_labels,
        softmax(unknown_logits, temperature),
        reject_index=reject_index,
    )
    chosen = choose_threshold(curve, min_unknown_rejected)
    return CalibrationReport(
        temperature=temperature,
        ece_before=before,
        ece_after=after,
        chosen=chosen,
        min_unknown_rejected=min_unknown_rejected,
        curve=curve,
        high=choose_high(curve, chosen),
    )


def held_out(
    report: CalibrationReport,
    test_logits: Floats,
    test_labels: Ints,
    unknown_logits: Floats,
    reject_index: int | None = None,
) -> dict[str, object]:
    """The chosen and high cuts measured on data that chose nothing, for the report.

    Temperature and thresholds come from validation and one half of the unknowns. Here
    they meet the test split and the other half, so the numbers are not flattered by
    having picked them.
    """
    out: dict[str, object] = {"test_count": len(test_labels), "unknown_count": len(unknown_logits)}
    known = softmax(test_logits, report.temperature)
    unknown = softmax(unknown_logits, report.temperature)
    for key, point in (("chosen", report.chosen), ("high", report.high)):
        if point is None or len(test_labels) == 0:
            out[key] = None
            continue
        cut = np.array([point.threshold])
        measured = threshold_curve(known, test_labels, unknown, cut, reject_index)[0]
        out[key] = asdict(measured)
    return out
