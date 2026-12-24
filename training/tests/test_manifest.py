"""Backlog P3-01 and P3-04. Registry T-014. The dataset rules."""

from pathlib import Path

import pytest

from roshni_train.manifest import Manifest, ManifestError, Row, read, summary, validate, write


def rows(
    label: str, split: str, n: int, condition: str = "normal", person: bool = False
) -> list[Row]:
    return [Row(f"{label}/{split}/{i}.jpg", label, condition, split, person) for i in range(n)]


def good() -> Manifest:
    return Manifest(
        tuple(
            rows("pkr_500", "train", 20)
            + rows("pkr_500", "val", 5)
            + rows("pkr_5000", "train", 20, "dark")
            + rows("pkr_5000", "val", 5)
            + rows("unknown", "unknown", 10)
        )
    )


def test_good_manifest_validates() -> None:
    validate(good())


def test_classes_exclude_unknown() -> None:
    assert good().classes == ("pkr_500", "pkr_5000")


def test_person_is_rejected_first() -> None:
    m = Manifest((*good().rows, Row("x.jpg", "pkr_500", "normal", "train", True)))
    with pytest.raises(ManifestError, match="contain a person"):
        validate(m)


def test_unknown_never_trains() -> None:
    m = Manifest((*good().rows, Row("u.jpg", "unknown", "normal", "train", False)))
    with pytest.raises(ManifestError, match="only be in the unknown split"):
        validate(m)


def test_known_item_not_in_unknown_split() -> None:
    m = Manifest((*good().rows, Row("k.jpg", "pkr_500", "normal", "unknown", False)))
    with pytest.raises(ManifestError, match="is in the unknown split"):
        validate(m)


def test_class_needs_validation_images() -> None:
    m = Manifest(
        tuple(
            rows("pkr_500", "train", 20)
            + rows("pkr_5000", "train", 20)
            + rows("pkr_5000", "val", 2)
        )
    )
    with pytest.raises(ManifestError, match="no validation images"):
        validate(m)


def test_class_needs_enough_training_images() -> None:
    m = Manifest(tuple(rows("pkr_500", "train", 3) + rows("pkr_500", "val", 2)))
    with pytest.raises(ManifestError, match="needs 20"):
        validate(m)


def test_bad_split_and_condition() -> None:
    with pytest.raises(ManifestError, match="unknown split"):
        validate(Manifest((Row("a.jpg", "pkr_500", "normal", "training", False),)))
    with pytest.raises(ManifestError, match="unknown condition"):
        validate(Manifest((Row("a.jpg", "pkr_500", "sunny", "train", False),)))


def test_duplicate_path() -> None:
    m = Manifest((*good().rows, good().rows[0]))
    with pytest.raises(ManifestError, match="listed twice"):
        validate(m)


def test_missing_file_when_checking(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="missing file"):
        validate(good(), check_files=tmp_path)


def test_round_trip_and_digest(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    write(good(), path)
    again = read(path)
    assert again == good()
    assert again.digest() == good().digest()
    assert len(again.digest()) == 16


def test_digest_changes_with_content() -> None:
    changed = Manifest((*good().rows[:-1], Row("other.jpg", "unknown", "normal", "unknown", False)))
    assert changed.digest() != good().digest()


def test_summary_counts() -> None:
    s = summary(good())
    assert s["split"] == {"train": 40, "val": 10, "unknown": 10}
    assert s["condition"]["dark"] == 20
    assert s["label"]["unknown"] == 10


# Source and group columns, 2026-10-02. D-036, D-038, D-040.


def test_person_allowed_in_public_rows() -> None:
    public = Row("ds/p.jpg", "pkr_500", "normal", "train", True, source="dollar_street")
    validate(Manifest((*good().rows, public)))


def test_person_still_rejected_in_own_rows() -> None:
    own = Row("own/p.jpg", "pkr_500", "normal", "train", True, source="own")
    with pytest.raises(ManifestError, match="contain a person"):
        validate(Manifest((*good().rows, own)))


def test_group_may_not_span_splits() -> None:
    a = Row("clip1/0.jpg", "pkr_500", "normal", "train", False, group="clip1")
    b = Row("clip1/1.jpg", "pkr_500", "normal", "val", False, group="clip1")
    with pytest.raises(ManifestError, match="group clip1 is in both train and val"):
        validate(Manifest((*good().rows, a, b)))


def test_row_without_group_is_its_own_group() -> None:
    assert Row("a.jpg", "pkr_500", "normal", "train", False).group_key == "a.jpg"


def test_old_manifest_reads_with_defaults(tmp_path: Path) -> None:
    path = tmp_path / "old.csv"
    path.write_text(
        "path,label,condition,split,contains_person\na.jpg,pkr_500,normal,train,false\n",
        encoding="utf-8",
    )
    row = read(path).rows[0]
    assert (row.source, row.group) == ("own", "")


def test_digest_unchanged_for_rows_without_source_or_group() -> None:
    expected = "pkr_500/train/0.jpg|pkr_500|normal|train|False\n"
    import hashlib

    one = Manifest((good().rows[0],))
    assert one.digest() == hashlib.sha256(expected.encode()).hexdigest()[:16]


def test_round_trip_keeps_source_and_group(tmp_path: Path) -> None:
    row = Row("c/0.jpg", "pkr_500", "worn", "train", False, source="kaggle_x", group="c")
    path = tmp_path / "m.csv"
    write(Manifest((row,)), path)
    assert read(path).rows == (row,)
    assert summary(read(path))["source"] == {"kaggle_x": 1}


def test_prune_moves_rare_classes_to_unknown() -> None:
    from roshni_train.manifest import prune

    m = Manifest(tuple(rows("cup", "train", 50) + rows("cup", "val", 5) + rows("wok", "train", 3)))
    pruned, rare = prune(m, 40)
    assert rare == ["wok"]
    assert pruned.classes == ("cup",)
    woks = [r for r in pruned.rows if r.path.startswith("wok/")]
    assert {(r.label, r.split) for r in woks} == {("unknown", "unknown")}


def test_cli_prune(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from roshni_train.cli import main

    path = tmp_path / "m.csv"
    write(Manifest(tuple(rows("cup", "train", 50) + rows("wok", "train", 3))), path)
    assert main(["manifest", "prune", str(path), "--min-per-class", "10"]) == 0
    assert "wok has under 10 training rows" in capsys.readouterr().out
    assert read(path).classes == ("cup",)
