from collections import Counter
from pathlib import Path

import pytest

from roshni_train import v9data
from roshni_train.v9data import Row


def test_hamming_and_groups_join_near_copies_only() -> None:
    a = 0xFFFF_0000_FFFF_0000
    near = a ^ 0b111  # 3 bits off
    far = ~a & (2**64 - 1)
    groups = v9data.copy_groups({"a": a, "b": near, "c": far})
    assert groups["a"] == groups["b"] == "a"
    assert groups["c"] == "c"


def test_groups_do_not_chain() -> None:
    a = 0
    b = 0b111111  # 6 bits from a
    c = 0b111111_111111  # 6 bits from b, 12 from a
    groups = v9data.copy_groups({"x": a, "y": b, "z": c})
    assert groups == {"x": "x", "y": "x", "z": "z"}


def test_group_split_keeps_copies_out_of_train() -> None:
    assert v9data.group_split(["train", "test"]) == "test"
    assert v9data.group_split(["train", "val"]) == "val"
    assert v9data.group_split(["train"]) == "train"


@pytest.mark.parametrize(
    ("box", "ok"),
    [
        ((0.1, 0.1, 0.5, 0.5), True),
        ((0.1, 0.1, 0.1, 0.5), False),
        ((0.0, 0.0, 1.0, 1.0), False),
        ((0.5, 0.5, 0.51, 0.51), False),
        ((0.0, 0.4, 0.9, 0.45), False),
    ],
)
def test_good_box(box: tuple[float, float, float, float], ok: bool) -> None:
    assert v9data.good_box(*box) is ok


def test_target_of_uses_wildcard_and_stops_on_unknown() -> None:
    assert v9data.target_of("Pencil", {"pencil": "pen"}) == "pen"
    assert v9data.target_of("32", {"*": "medicine"}) == "medicine"
    with pytest.raises(ValueError, match="not in the v9 table"):
        v9data.target_of("cat", {"pencil": "pen"})


def test_odd_name_flags_readme_lines_not_numbers() -> None:
    table = {"*": "medicine"}
    assert v9data.odd_name("medicine", "- collect - organize images", table)
    assert not v9data.odd_name("medicine", "32", table)
    assert not v9data.odd_name("pot", "pot", {"pot": "pot"})


def test_confused_needs_another_old_class_sure_and_on_top() -> None:
    box = (0.1, 0.1, 0.5, 0.5)
    assert v9data.confused([(62, box)], [(52, 0.8, box)])
    assert not v9data.confused([(62, box)], [(62, 0.9, box)])
    assert not v9data.confused([(62, box)], [(52, 0.5, box)])
    assert not v9data.confused([(62, box)], [(52, 0.9, (0.6, 0.6, 0.9, 0.9))])
    assert not v9data.confused([(100, box)], [(52, 0.9, box)])


def test_cap_empty_keeps_ten_percent() -> None:
    names = [f"f{i}" for i in range(90)] + [f"e{i}" for i in range(50)]
    empty = {f"e{i}" for i in range(50)}
    kept = v9data.cap_empty(names, empty)
    assert sum(n in empty for n in kept) == 10
    assert v9data.cap_empty(names, empty) == kept


def test_cap_classes_stops_near_cap_and_is_stable() -> None:
    images = {f"i{i}": [100] for i in range(50)} | {f"j{i}": [101] for i in range(5)}
    kept = v9data.cap_classes(images, 10)
    assert sum(n.startswith("i") for n in kept) == 10
    assert sum(n.startswith("j") for n in kept) == 5
    assert v9data.cap_classes(images, 10) == kept


def test_per_class_sample_covers_every_class() -> None:
    classes_of = {f"a{i}": {0} for i in range(20)} | {"b": {1}}
    chosen = v9data.per_class_sample(classes_of, 5)
    assert "b" in chosen
    assert len(chosen) == 6


def test_repeat_factor() -> None:
    counts = Counter({0: 2000, 1: 500, 2: 10, 3: 1999})
    assert v9data.repeat_factor([0], counts, 2000) == 1
    assert v9data.repeat_factor([3], counts, 2000) == 1
    assert v9data.repeat_factor([0, 1], counts, 2000) == 2
    assert v9data.repeat_factor([2], counts, 2000) == v9data.MAX_REPEAT
    assert v9data.repeat_factor([], counts, 2000) == 1


def test_row_round_trip() -> None:
    row = Row("ab", "pot", "train/x.jpg", 10, 2**63 + 5, [("pot", 0.1, 0.2, 0.3, 0.4)])
    row.pseudo = {"m": [(5, 0.9, 0.1, 0.1, 0.2, 0.2)]}
    assert Row.from_json(row.to_json()) == row


def test_clean_drops_copies_bad_boxes_and_adds_pseudo() -> None:
    index = {"pot": 100, "cup": 33}
    rows = [
        Row("s1", "pot", "train/a.jpg", 1, 0, [("pot", 0.1, 0.1, 0.5, 0.5)]),
        Row("s1", "pot", "train/a2.jpg", 1, 0, [("pot", 0.1, 0.1, 0.5, 0.5)]),
        Row("s2", "pot", "test/b.jpg", 1, 1, [("pot", 0.1, 0.1, 0.5, 0.5)]),
        Row("s3", "pot", "train/c.jpg", 1, 2**64 - 1, [("pot", 0.0, 0.0, 1.0, 1.0)]),
    ]
    rows[3].pseudo = {"m": [(33, 0.9, 0.6, 0.6, 0.9, 0.9)]}
    done, notes = v9data.clean(rows, {"pot": "pot"}, index, True, "m")
    assert notes["identical"] == 1
    assert notes["near copy"] == 1
    assert notes["bad box"] == 1
    assert {c.split for c in done} == {"test", "train"}
    group = next(c for c in done if c.split == "test")
    assert group.row.sha == "s1"
    full = next(c for c in done if c.row.sha == "s3")
    assert full.labelled == []
    assert full.lines and full.lines[0].startswith("33 ")


def test_review_round_trip(tmp_path: Path) -> None:
    row = Row("ab", "pot", "x.jpg", 1, 0, [])
    path = tmp_path / "review.csv"
    items = [v9data.Clean(row, "train", [], [], ["confused"])]
    v9data.write_review(path, items)
    assert v9data.read_marks(path) == {}
    path.write_text(
        path.read_text(encoding="utf-8").replace("confused,", "confused,N "), encoding="utf-8"
    )
    marks = v9data.read_marks(path)
    assert marks == {"ab": "n"}
    v9data.write_review(path, items, marks)  # a rebuild keeps the mark
    assert v9data.read_marks(path) == {"ab": "n"}
