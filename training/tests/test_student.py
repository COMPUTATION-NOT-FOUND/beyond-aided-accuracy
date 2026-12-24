"""The student set builder's parts, D-097."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from roshni_train import boxes, detect, student

TABLES = Path(__file__).parent.parent / "tables"
VOC = """<annotation><filename>{name}</filename>
<object><name>{label}</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>50</xmax><ymax>60</ymax>
</bndbox></object></annotation>"""


def _index() -> dict[str, int]:
    return {c.label: i for i, c in enumerate(detect.read_classes(TABLES / "student_detect.csv"))}


def _map(source: str) -> dict[str, str]:
    return student.read_map(TABLES / "student_classes.csv")[source]


def test_tables_agree() -> None:
    index = _index()
    assert len(index) == 10
    assert list(index)[-2:] == ["person", "other"]
    table = student.read_map(TABLES / "student_classes.csv")
    targets = {t for m in table.values() for t in m.values()}
    assert targets - {student.SKIP} <= set(index)


def test_source_key_is_the_first_word() -> None:
    assert student.source_key("Id card detection.v2i.voc.zip") == "id"
    assert student.source_key("Laptop.v1-test-dataset.voc.zip") == "laptop"
    assert student.source_key("Stationary Items Dataset.v8i.voc.zip") == "stationary"


def test_split_follows_roboflow_and_holds_out_a_test_share() -> None:
    assert student.split_for("test/a.jpg", True) == "test"
    assert student.split_for("valid/a.jpg", True) == "val"
    assert student.split_for("train/a.jpg", True) == "train"
    names = [f"train/{i}.jpg" for i in range(1000)]
    share = sum(student.split_for(n, False) == "test" for n in names) / len(names)
    assert 0.04 < share < 0.12


def test_voc_rows_map_skip_and_refuse_unknown() -> None:
    index = _index()
    found = [
        boxes.Box(Path("a.jpg"), "Backpack", 0, 0, 50, 100),
        boxes.Box(Path("a.jpg"), "no backpack", 0, 0, 50, 100),
    ]
    rows = student.voc_rows(found, (100, 100), _map("backpack"), index)
    assert rows == [f"{index['backpack']} 0.250000 0.500000 0.500000 1.000000"]
    with pytest.raises(ValueError, match="not in the student table"):
        unknown = [boxes.Box(Path("a.jpg"), "cat", 0, 0, 1, 1)]
        student.voc_rows(unknown, (10, 10), _map("backpack"), index)


def test_base_classes_map_and_the_rest_are_other() -> None:
    index = _index()
    mapping = student.base_mapping(["person", "car", "cell phone", "book"], _map("base"), index)
    assert mapping == {
        0: index["person"],
        1: index["other"],
        2: index["phone"],
        3: index["notebook"],
    }


def test_kind_prefers_items_then_person() -> None:
    index = _index()
    p, o, n = index["person"], index["other"], index["notebook"]
    assert student.kind_of(f"{p} .5 .5 .1 .1\n{n} .5 .5 .1 .1\n", index) == "items"
    assert student.kind_of(f"{o} .5 .5 .1 .1\n{p} .5 .5 .1 .1\n", index) == "person"
    assert student.kind_of(f"{o} .5 .5 .1 .1\n", index) == "other"
    assert student.kind_of("", index) is None


def test_capped_is_stable_and_bounded() -> None:
    names = [str(i) for i in range(100)]
    assert student.capped(names, 10) == student.capped(list(reversed(names)), 10)
    assert len(student.capped(names, 10)) == 10


def test_pseudo_boxes_only_when_sure_and_free() -> None:
    lines = ["0 0.250000 0.250000 0.500000 0.500000"]
    found = [
        (3, 0.9, (0.0, 0.0, 0.5, 0.5)),  # on the labelled box
        (3, 0.3, (0.6, 0.6, 0.9, 0.9)),  # not sure
        (8, 0.8, (0.6, 0.6, 0.9, 0.9)),  # sure and free
    ]
    assert student.add_pseudo(lines, found) == [*lines, "8 0.750000 0.750000 0.300000 0.300000"]


def test_roboflow_set_lands_in_yolo_layout(tmp_path: Path) -> None:
    index = _index()
    src = tmp_path / "src"
    for split, label in (("train", "phone"), ("test", "Phone")):
        (src / split).mkdir(parents=True)
        Image.new("RGB", (100, 100)).save(src / split / f"{split}.jpg")
        (src / split / f"{split}.xml").write_text(VOC.format(name=f"{split}.jpg", label=label))
    counts = student.build_roboflow(src, "phone", tmp_path / "out", _map("phone"), index)
    assert counts == {"train": 1, "test": 1}
    rows = [p.read_text().split() for p in (tmp_path / "out" / "labels").rglob("*.txt")]
    assert all(r[0] == str(index["phone"]) for r in rows)
    assert rows[0][1:] == ["0.300000", "0.400000", "0.400000", "0.400000"]


def test_base_set_is_remapped_and_capped(tmp_path: Path) -> None:
    index = _index()
    base = tmp_path / "base"
    for split in ("train", "val"):
        (base / "images" / split).mkdir(parents=True)
        (base / "labels" / split).mkdir(parents=True)
    for i, cls in enumerate([0, 1, 1, 1, 2]):  # person, car, car, car, cell phone
        Image.new("RGB", (8, 8)).save(base / "images" / "train" / f"{i}.jpg")
        (base / "labels" / "train" / f"{i}.txt").write_text(f"{cls} 0.5 0.5 0.2 0.2\n")
    mapping = student.base_mapping(["person", "car", "cell phone"], _map("base"), index)
    caps = {"items": 5, "person": 5, "other": 2}
    counts = student.build_base(base, tmp_path / "out", mapping, index, caps)
    assert counts == {"train items": 1, "train person": 1, "train other": 2}
