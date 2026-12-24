"""D-066. Extra sets join a base manifest that stays exactly as it was."""

from pathlib import Path

import pytest

from roshni_train.extend import extend
from roshni_train.intake import IntakeError
from roshni_train.manifest import Manifest, Row

BASE = Manifest(
    (
        Row("ds/a.jpg", "car", "normal", "train", False, "ds", "ds:a"),
        Row("ds/b.jpg", "spices", "normal", "test", False, "ds", "ds:b"),
        Row("ds/u.jpg", "unknown", "normal", "unknown", False, "ds", "ds:u"),
    )
)


def row(path: str, label: str, group: str, split: str = "train") -> Row:
    return Row(path, label, "normal", split, False, "rf", group)


def test_base_rows_stay_first_and_unchanged() -> None:
    extra = Manifest((row("rf/1.jpg", "Toyota_corolla", "rf:1", "val"),))
    merged, counts = extend(BASE, extra, {"Toyota_corolla": "car"})
    assert merged.rows[:3] == BASE.rows
    assert merged.rows[3] == row("rf/1.jpg", "car", "rf:1", "val")
    assert counts == {"car": 1}


def test_skip_and_unknown_are_dropped() -> None:
    extra = Manifest(
        (
            row("rf/1.jpg", "Coin", "rf:1"),
            row("rf/2.jpg", "Lentil", "rf:2"),
            row("rf/3.jpg", "Other", "rf:3", "unknown"),
        )
    )
    merged, counts = extend(BASE, extra, {"Coin": "skip", "Lentil": "unknown", "Other": "car"})
    assert merged == BASE
    assert counts == {}


def test_a_label_outside_the_base_stops() -> None:
    extra = Manifest((row("rf/1.jpg", "Samosa", "rf:1"),))
    with pytest.raises(IntakeError, match="Samosa"):
        extend(BASE, extra)


def test_cap_takes_whole_groups_per_source_and_label() -> None:
    extra = Manifest(
        tuple(row(f"rf/{g}{i}.jpg", "car", f"rf:{g}") for g in "abcdef" for i in range(3))
    )
    merged, counts = extend(BASE, extra, cap=5)
    added = merged.rows[3:]
    assert counts == {"car": 6}
    groups = {r.group for r in added}
    assert len(groups) == 2
    assert all(sum(r.group == g for r in added) == 3 for g in groups)
    again, _ = extend(BASE, extra, cap=5)
    assert again == merged


def test_cli_extend(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from roshni_train import manifest
    from roshni_train.cli import main

    manifest.write(BASE, tmp_path / "base.csv")
    manifest.write(Manifest((row("rf/1.jpg", "Spice", "rf:1"),)), tmp_path / "extra.csv")
    (tmp_path / "labels.csv").write_text("from,to\nSpice,spices\n", encoding="utf-8")
    args = [
        "manifest",
        "extend",
        str(tmp_path / "base.csv"),
        str(tmp_path / "extra.csv"),
        "--out",
        str(tmp_path / "out.csv"),
        "--labels",
        str(tmp_path / "labels.csv"),
    ]
    assert main(args) == 0
    assert "spices: 1 added" in capsys.readouterr().out
    assert len(manifest.read(tmp_path / "out.csv").rows) == 4
