"""Backlog P1-03 and P3-04. Registry T-002. The command line stages end to end."""

import json
from pathlib import Path

import numpy as np
import pytest

from roshni_train.cli import main
from roshni_train.manifest import Manifest, Row, write


def manifest_file(tmp_path: Path, good: bool = True) -> Path:
    rows = [Row(f"a/{i}.jpg", "pkr_500", "normal", "train", False) for i in range(20)]
    rows += [Row(f"a/v{i}.jpg", "pkr_500", "normal", "val", False) for i in range(3)]
    if not good:
        rows.append(Row("p.jpg", "pkr_500", "normal", "train", True))
    path = tmp_path / "m.csv"
    write(Manifest(tuple(rows)), path)
    return path


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "roshni-train 0.1.0" in capsys.readouterr().out


def test_manifest_validate_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["manifest", "validate", str(manifest_file(tmp_path))]) == 0
    assert "valid, 23 rows, 1 classes" in capsys.readouterr().out


def test_manifest_validate_rejects_person(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["manifest", "validate", str(manifest_file(tmp_path, good=False))]) == 1
    assert "contain a person" in capsys.readouterr().out


def test_manifest_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["manifest", "summary", str(manifest_file(tmp_path))]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["split"] == {"train": 20, "val": 3}


def test_calibrate_writes_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, 400)
    logits = rng.normal(0, 1, (400, 4))
    correct = rng.random(400) < 0.9
    logits[np.arange(400), labels] += np.where(correct, 5.0, -1.0)
    npz = tmp_path / "logits.npz"
    np.savez(npz, val_logits=logits, val_labels=labels, unknown_logits=rng.normal(0, 0.3, (200, 4)))
    out = tmp_path / "report.json"
    assert main(["calibrate", str(npz), "--out", str(out), "--min-unknown-rejected", "0.8"]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["chosen"]["unknown_rejected"] >= 0.8
    assert "known accuracy" in capsys.readouterr().out


def test_calibrate_fails_when_unknowns_cannot_be_rejected(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 4, 100)
    logits = rng.normal(0, 1, (100, 4))
    logits[np.arange(100), labels] += 5.0
    npz = tmp_path / "logits.npz"
    np.savez(npz, val_logits=logits, val_labels=labels, unknown_logits=logits * 3)
    assert (
        main(
            [
                "calibrate",
                str(npz),
                "--out",
                str(tmp_path / "r.json"),
                "--min-unknown-rejected",
                "0.99",
            ]
        )
        == 1
    )


@pytest.mark.slow
def test_train_then_calibrate_from_the_command_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.test_train import synthetic_dataset

    data = tmp_path / "data"
    manifest = synthetic_dataset(data, per_class=20)
    csv = tmp_path / "m.csv"
    write(manifest, csv)
    run = tmp_path / "run"
    args = [
        "train",
        str(csv),
        "--root",
        str(data),
        "--out",
        str(run),
        "--epochs",
        "1",
        "--batch-size",
        "8",
    ]
    assert main([*args, "--no-pretrained", "--freeze-epochs", "0", "--device", "cpu"]) == 0
    assert "best val accuracy" in capsys.readouterr().out
    out = tmp_path / "calibration.json"
    code = main(
        ["calibrate", str(run / "logits.npz"), "--out", str(out), "--min-unknown-rejected", "0.0"]
    )
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["curve"]


def test_export_from_the_command_line_explains_itself_off_linux(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    if sys.platform == "linux":
        pytest.skip("covers the Windows refusal")
    run = tmp_path / "run"
    run.mkdir()
    (run / "train_report.json").write_text(json.dumps({"classes": ["a", "b"]}), encoding="utf-8")
    assert main(["export", str(run), "--out", str(tmp_path / "m.tflite")]) == 1
    assert "Linux only" in capsys.readouterr().out


def test_manifest_group_writes_groups_and_splits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from PIL import Image

    rows = []
    for g in range(6):
        noise = np.random.default_rng(g).integers(0, 255, (32, 32, 3), dtype=np.uint8)
        image = Image.fromarray(noise)
        for i in range(2):
            name = f"g{g}_{i}.png"
            image.save(tmp_path / name)
            rows.append(Row(name, "pkr_500", "normal", "train", False))
    path = tmp_path / "m.csv"
    write(Manifest(tuple(rows)), path)
    assert main(["manifest", "group", str(path), "--root", str(tmp_path), "--val", "0.3"]) == 0
    assert "12 rows in 6 groups" in capsys.readouterr().out
    from roshni_train.manifest import read, validate

    validate(read(path), min_per_class=2)
