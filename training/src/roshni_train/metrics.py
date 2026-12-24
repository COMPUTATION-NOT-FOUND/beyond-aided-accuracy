"""Evaluation numbers for the training report. Backlog P3-05 and P4-04, D-040.

Pure numpy so they are tested without torch. Known set numbers only. Unknown rejection
is calibration's job and is always reported on its own, never folded in here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def cross_entropy(logits: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log likelihood of the true class. Used for early stopping ties."""
    if len(labels) == 0:
        return 0.0
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(labels)), labels].mean())


def confusion_matrix(predicted: np.ndarray, labels: np.ndarray, classes: int) -> list[list[int]]:
    """Rows are the true class, columns the predicted class."""
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (labels, predicted), 1)
    return [[int(v) for v in row] for row in matrix]


def accuracy_by(keys: Sequence[str], predicted: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Accuracy per key, for example per source, so public and own data are reported apart."""
    out: dict[str, float] = {}
    for key in sorted(set(keys)):
        mask = np.array([k == key for k in keys])
        out[key] = float((predicted[mask] == labels[mask]).mean())
    return out


def denomination(class_id: str) -> str | None:
    """pkr_500_front and pkr_500 both give 500. Anything else gives None."""
    parts = class_id.split("_")
    if len(parts) >= 2 and parts[0] == "pkr" and parts[1].isdigit():
        return parts[1]
    return None


def denomination_accuracy(
    classes: Sequence[str], predicted: np.ndarray, labels: np.ndarray
) -> float | None:
    """Right value regardless of side. None when the classes are not notes.

    This is the number that matters for safety. Saying 500 for the back of a 500 is right,
    the side is only a training aid.
    """
    values = [denomination(c) for c in classes]
    if len(labels) == 0 or any(v is None for v in values):
        return None
    hits = [values[p] == values[t] for p, t in zip(predicted, labels, strict=True)]
    return float(np.mean(hits))
