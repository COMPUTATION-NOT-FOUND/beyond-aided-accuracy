"""Backlog P4-01, D-034. Registry T-033. Drafting Urdu names for a model's classes."""

from pathlib import Path

import pytest

from roshni_train.names import Name, draft, read_csv, write_csv

DICTIONARY = Path(__file__).parent.parent / "tables" / "urdu_dictionary.csv"


def test_dictionary_is_well_formed() -> None:
    names = read_csv(DICTIONARY)
    assert len(names) > 100
    for n in names.values():
        assert n.id == n.id.lower().strip()
        assert " " not in n.id
        assert n.urdu.strip() and n.transliteration.strip()
        assert not any("a" <= ch.lower() <= "z" for ch in n.urdu)


def test_draft_matches_exact_and_plural() -> None:
    dictionary = {"cup": Name("cup", "کپ", "cup"), "shoes": Name("shoes", "جوتے", "jootay")}
    names, missing = draft(["cups", "shoe", "cup", "wok"], dictionary, {})
    assert [n.urdu for n in names] == ["کپ", "جوتے", "کپ", ""]
    assert [n.id for n in names] == ["cups", "shoe", "cup", "wok"]
    assert missing == ["wok"]


def test_signed_off_rows_are_never_overwritten() -> None:
    dictionary = {"cup": Name("cup", "کپ", "cup")}
    existing = {"cup": Name("cup", "پیالی", "pyaali", "2026-10-02 native speaker")}
    names, _ = draft(["cup"], dictionary, existing)
    assert names == [existing["cup"]]


def test_round_trip_and_export_reads_it(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from roshni_train.export import read_names

    path = tmp_path / "names.csv"
    write_csv([Name("cup", "کپ", "cup"), Name("wok", "", "")], path)
    assert read_csv(path)["cup"] == Name("cup", "کپ", "cup")
    assert read_names(path, ["cup", "wok"]) == {"cup": {"urdu": "کپ", "transliteration": "cup"}}


def test_missing_file_reads_empty(tmp_path: Path) -> None:
    assert read_csv(tmp_path / "none.csv") == {}


def test_cli_names(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from roshni_train.cli import main
    from roshni_train.manifest import Manifest, Row, write

    rows = [Row(f"{c}.jpg", c, "normal", "train", False) for c in ("cup", "wok")]
    write(Manifest(tuple(rows)), tmp_path / "m.csv")
    out = tmp_path / "names.csv"
    assert main(["names", str(tmp_path / "m.csv"), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "2 classes" in text
    assert "1 drafts await native sign off" in text
    assert "no name for wok" in text
    assert read_csv(out)["cup"].urdu == "کپ"


def test_names_csv_uses_lf(tmp_path: Path) -> None:
    path = tmp_path / "names.csv"
    write_csv([Name("cup", "کپ", "cup")], path)
    assert b"\r\n" not in path.read_bytes()
