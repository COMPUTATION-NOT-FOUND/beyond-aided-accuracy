"""Backlog P4-11, D-041. Registry T-030. The foreign model harness with a fake model."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from roshni_train.baseline import as_probabilities, evaluate, preprocess, read_labels
from roshni_train.manifest import Manifest, Row


def test_resnet_v2_scales_to_minus_one_one() -> None:
    white = preprocess(Image.new("RGB", (10, 10), (255, 255, 255)), "resnet_v2", "nhwc")
    black = preprocess(Image.new("RGB", (10, 10), (0, 0, 0)), "resnet_v2", "nhwc")
    assert white.shape == (1, 224, 224, 3)
    assert np.allclose(white, 1.0)
    assert np.allclose(black, -1.0)


def test_nchw_layout_and_imagenet_matches_training() -> None:
    from roshni_train.data import to_tensor

    image = Image.new("RGB", (30, 20), (10, 120, 240))
    ours = to_tensor(image).numpy()
    assert np.allclose(preprocess(image, "imagenet", "nchw")[0], ours, atol=1e-5)


def test_bad_mode_and_layout() -> None:
    with pytest.raises(ValueError, match="preprocess"):
        preprocess(Image.new("RGB", (4, 4)), "caffe", "nhwc")
    with pytest.raises(ValueError, match="layout"):
        preprocess(Image.new("RGB", (4, 4)), "unit", "hwc")


def test_probabilities_kept_and_logits_softmaxed() -> None:
    assert np.allclose(as_probabilities(np.array([[0.2, 0.8]])), [0.2, 0.8])
    assert np.allclose(as_probabilities(np.array([0.0, 0.0])), [0.5, 0.5])


def make(root: Path) -> Manifest:
    rows = []
    for name, label, split, colour in [
        ("a.png", "pkr_500_front", "val", (250, 0, 0)),
        ("b.png", "pkr_500_back", "val", (0, 250, 0)),
        ("c.png", "pkr_1000_front", "val", (0, 0, 250)),
        ("u.png", "unknown", "unknown", (90, 90, 90)),
    ]:
        Image.new("RGB", (8, 8), colour).save(root / name)
        rows.append(Row(name, label, "normal", split, False))
    return Manifest(tuple(rows))


def fake(batch: np.ndarray) -> np.ndarray:
    """Red is 500 front, sure. Green is 500 front, unsure. Blue is 1000. Grey is unsure."""
    r, g, b = (float(batch[0, ..., c].mean()) for c in range(3))
    if r > 0.5:
        return np.array([[0.97, 0.01, 0.02]])
    if g > 0.5:
        return np.array([[0.6, 0.3, 0.1]])
    if b > 0.5:
        return np.array([[0.01, 0.01, 0.98]])
    return np.array([[0.4, 0.3, 0.3]])


def test_evaluate_reports_known_and_unknown_apart(tmp_path: Path) -> None:
    labels = ["pkr_500_front", "pkr_500_back", "pkr_1000_front"]
    report = evaluate(fake, labels, make(tmp_path), tmp_path, "unit", "nhwc")
    assert report.known_count == 3
    assert report.unknown_count == 1
    assert report.known_accuracy == pytest.approx(2 / 3)
    assert report.known_value_accuracy == 1.0
    at_09 = next(r for r in report.rejection if r["threshold"] == 0.9)
    assert at_09["known_rejected"] == pytest.approx(1 / 3)
    assert at_09["known_accuracy_when_kept"] == 1.0
    assert at_09["unknown_rejected"] == 1.0


def test_output_count_must_match_labels(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="3 outputs, labels file has 2"):
        evaluate(fake, ["a", "b"], make(tmp_path), tmp_path, "unit", "nhwc")


def test_labels_file(tmp_path: Path) -> None:
    path = tmp_path / "labels.txt"
    path.write_text("pkr_10_front\n\npkr_10_back\nunknown\n", encoding="utf-8")
    assert read_labels(path) == ["pkr_10_front", "pkr_10_back", "unknown"]


def test_cli_refuses_off_linux(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import sys

    from roshni_train.cli import main

    if sys.platform == "linux":
        pytest.skip("covers the Windows and macOS refusal")
    args = ["baseline", "m.tflite", "--labels", "l", "--csv", "c", "--root", str(tmp_path)]
    assert main(args) == 1
    assert "Linux only" in capsys.readouterr().out
