"""Backlog P3-05, P4-04, D-044. Registry T-034. The run write up."""

import json
from pathlib import Path

import pytest

from roshni_train.report import render, worst_confusions, write

TRAIN = {
    "classes": ["pkr_500_back", "pkr_500_front", "pkr_1000_front"],
    "config": {"backbone": "mobilenet_v3_large"},
    "epochs_run": 9,
    "seconds": 120.5,
    "manifest_digest": "m",
    "weights_digest": "w",
    "best_val_accuracy": 0.9,
    "test_accuracy": 0.88,
    "val_denomination_accuracy": 0.95,
    "test_denomination_accuracy": 0.94,
    "test_accuracy_by_source": {"pk_currency": 0.88},
    "val_confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "test_confusion_matrix": [[8, 2, 0], [0, 9, 1], [3, 0, 7]],
}
POINT = {
    "threshold": 0.8,
    "known_accuracy": 0.85,
    "known_rejected": 0.1,
    "accepted_precision": 0.95,
    "unknown_rejected": 0.92,
}
CALIBRATION = {
    "temperature": 1.4,
    "ece_before": 0.08,
    "ece_after": 0.02,
    "min_unknown_rejected": 0.9,
    "chosen": POINT,
    "high": None,
    "held_out": {"test_count": 30, "unknown_count": 100, "chosen": POINT, "high": None},
}


def test_worst_confusions_largest_first() -> None:
    out = worst_confusions(TRAIN["test_confusion_matrix"], TRAIN["classes"])  # type: ignore[arg-type]
    assert out[0] == ("pkr_1000_front", "pkr_500_back", 3)
    assert out[1] == ("pkr_500_back", "pkr_500_front", 2)
    assert len(out) == 3


def test_render_keeps_known_and_unknown_apart() -> None:
    text = render(TRAIN, CALIBRATION, "Notes, first run")
    assert text.startswith("# Notes, first run")
    assert "| Accuracy, top class | 90.0% | 88.0% |" in text
    assert "| Note value right, side ignored | 95.0% | 94.0% |" in text
    assert "| Reject, held out | 0.800 | 85.0% | 10.0% | 95.0% | 92.0% |" in text
    assert "| Plain speech, held out | none |" in text
    assert "30 test items and 100 unknowns" in text
    assert "pkr_1000_front taken for pkr_500_back, 3 times" in text
    assert "pkr_500_front taken for pkr_1000_front, once" in text
    assert "—" not in text and ";" not in text


def test_render_without_calibration_says_it_does_not_ship() -> None:
    assert "does not ship without calibration" in render(TRAIN, None, "t")


def test_write_reads_a_run_folder(tmp_path: Path) -> None:
    (tmp_path / "train_report.json").write_text(json.dumps(TRAIN), encoding="utf-8")
    (tmp_path / "calibration.json").write_text(json.dumps(CALIBRATION), encoding="utf-8")
    out = tmp_path / "docs" / "r.md"
    write(tmp_path, out, "t")
    assert out.read_text(encoding="utf-8").startswith("# t")


def test_cli_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from roshni_train.cli import main

    (tmp_path / "train_report.json").write_text(json.dumps(TRAIN), encoding="utf-8")
    out = tmp_path / "r.md"
    assert main(["report", str(tmp_path), "--out", str(out), "--title", "Run"]) == 0
    assert out.is_file()
    assert str(out) in capsys.readouterr().out


def test_report_file_uses_lf(tmp_path: Path) -> None:
    (tmp_path / "train_report.json").write_text(json.dumps(TRAIN), encoding="utf-8")
    out = tmp_path / "r.md"
    write(tmp_path, out, "t")
    assert b"\r\n" not in out.read_bytes()
