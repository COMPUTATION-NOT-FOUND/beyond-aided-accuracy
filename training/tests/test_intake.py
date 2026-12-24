"""Backlog P4-08 and P4-12. Registry T-028. Public folders to manifest rows."""

from pathlib import Path

import pytest
from PIL import Image

from roshni_train.intake import IntakeError, currency_label, folders, plain_label, read_holdout
from roshni_train.manifest import Manifest, Row


def make(root: Path, layout: dict[str, int]) -> Path:
    public = root / "public" / "set"
    for folder, count in layout.items():
        (public / folder).mkdir(parents=True)
        for i in range(count):
            Image.new("RGB", (8, 8), (i, 0, 0)).save(public / folder / f"{i}.jpg")
    return public


@pytest.mark.parametrize(
    ("folder", "label"),
    [("500_front", "pkr_500_front"), ("5000_Back", "pkr_5000_back"), ("10 front", "pkr_10_front")],
)
def test_currency_folders(folder: str, label: str) -> None:
    assert currency_label(folder) == label


def test_currency_rejects_other_folders() -> None:
    assert currency_label("coins") is None
    assert currency_label("500") is None


def test_plain_labels() -> None:
    assert plain_label("Cooking Pots") == "cooking_pots"
    assert plain_label("tooth-brush") == "tooth_brush"
    assert plain_label("___") is None


def test_currency_intake(tmp_path: Path) -> None:
    public = make(tmp_path, {"500_front": 3, "500_back": 2, "coins": 4})
    result = folders(public, tmp_path, "kaggle_notes", Manifest(()), naming="currency")
    labels = sorted({r.label for r in result.manifest.rows})
    assert labels == ["pkr_500_back", "pkr_500_front"]
    assert result.skipped_folders == ["coins"]
    assert result.added == {"pkr_500_back": 2, "pkr_500_front": 3}
    first = result.manifest.rows[0]
    assert first.path.startswith("public/set/")
    assert (first.source, first.split, first.condition) == ("kaggle_notes", "train", "normal")


def test_holdout_becomes_unknown(tmp_path: Path) -> None:
    public = make(tmp_path, {"Cups": 2, "Shoes": 3})
    result = folders(public, tmp_path, "dollar_street", Manifest(()), holdout=frozenset({"shoes"}))
    unknown = [r for r in result.manifest.rows if r.label == "unknown"]
    assert len(unknown) == 3
    assert {r.split for r in unknown} == {"unknown"}


def test_existing_rows_kept_and_not_doubled(tmp_path: Path) -> None:
    public = make(tmp_path, {"cups": 2})
    own = Row("frames/x/0.jpg", "pkr_500_front", "normal", "train", False, group="x")
    once = folders(public, tmp_path, "ds", Manifest((own,))).manifest
    twice = folders(public, tmp_path, "ds", once).manifest
    assert once == twice
    assert once.rows[0] == own


def test_source_must_sit_under_root(tmp_path: Path) -> None:
    public = make(tmp_path / "elsewhere", {"cups": 1})
    with pytest.raises(IntakeError, match="must sit under"):
        folders(public, tmp_path / "root", "ds", Manifest(()))


def test_holdout_file(tmp_path: Path) -> None:
    path = tmp_path / "holdout.txt"
    path.write_text("# held out\nshoes\n\ncups\n", encoding="utf-8")
    assert read_holdout(path) == {"shoes", "cups"}
    assert read_holdout(None) == frozenset()


def test_cli_intake_reports_added_and_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from roshni_train.cli import main

    public = make(tmp_path, {"500_front": 4, "junk": 1})
    args = ["intake", "folders", str(public), "--root", str(tmp_path), "--source", "k"]
    assert main([*args, "--naming", "currency"]) == 0
    out = capsys.readouterr().out
    assert "skipped folder junk" in out
    assert "pkr_500_front: 4 added" in out


def test_whole_set_as_unknown(tmp_path: Path) -> None:
    public = make(tmp_path, {"cups": 2, "shoes": 1})
    result = folders(public, tmp_path, "ds", Manifest(()), all_unknown=True)
    assert {(r.label, r.split) for r in result.manifest.rows} == {("unknown", "unknown")}
