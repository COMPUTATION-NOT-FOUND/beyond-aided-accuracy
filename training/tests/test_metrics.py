"""Backlog P3-05, P4-04, D-040. Registry T-029. Report numbers on hand computed cases."""

import math

import numpy as np

from roshni_train.metrics import (
    accuracy_by,
    confusion_matrix,
    cross_entropy,
    denomination,
    denomination_accuracy,
)


def test_cross_entropy_of_uniform_logits() -> None:
    logits = np.zeros((2, 4))
    assert math.isclose(cross_entropy(logits, np.array([0, 3])), math.log(4))


def test_cross_entropy_empty() -> None:
    assert cross_entropy(np.zeros((0, 3)), np.zeros((0,), dtype=np.int64)) == 0.0


def test_confusion_matrix_rows_are_truth() -> None:
    predicted = np.array([0, 1, 1, 2])
    labels = np.array([0, 0, 1, 2])
    assert confusion_matrix(predicted, labels, 3) == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_accuracy_by_source() -> None:
    keys = ["own", "own", "kaggle", "kaggle"]
    out = accuracy_by(keys, np.array([0, 1, 0, 0]), np.array([0, 0, 0, 0]))
    assert out == {"kaggle": 1.0, "own": 0.5}


def test_denomination_parsing() -> None:
    assert denomination("pkr_500_front") == "500"
    assert denomination("pkr_5000") == "5000"
    assert denomination("shan_biryani") is None
    assert denomination("pkr_front") is None


def test_side_mistake_is_not_a_value_mistake() -> None:
    classes = ["pkr_500_back", "pkr_500_front", "pkr_1000_front"]
    predicted = np.array([1, 2])
    labels = np.array([0, 1])
    assert denomination_accuracy(classes, predicted, labels) == 0.5


def test_denomination_accuracy_is_none_for_products() -> None:
    assert denomination_accuracy(["cup", "pkr_500"], np.array([0]), np.array([0])) is None
