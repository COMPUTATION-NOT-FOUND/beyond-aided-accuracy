"""The detector dataset builder's pure parts, plan of 2026-10-25."""

from __future__ import annotations

from pathlib import Path

import pytest

from roshni_train import detect

TABLE = Path(__file__).parent.parent / "tables" / "detect_classes.csv"


def _classes() -> list[detect.DetectClass]:
    return [
        detect.DetectClass("person", ("person",), ("Person",), ("Person", "Man"), "", "", None),
        detect.DetectClass("cup", ("cup",), ("Cup",), ("Mug",), "", "", None),
        detect.DetectClass("door", (), (), ("Door",), "دروازہ", "darwaza", 2.0),
    ]


def test_the_real_table_reads_and_names_are_unique() -> None:
    classes = detect.read_classes(TABLE)
    assert len({c.label for c in classes}) == len(classes)
    for source in ("coco", "objects365", "openimages"):
        detect.index_by(classes, source)
    new = [c for c in classes if not c.coco]
    assert new and all(c.urdu and c.size_m for c in new)


def test_coco_numbers_map_to_ours_and_the_rest_drop() -> None:
    mapping = detect.coco_index(_classes(), ["person", "bicycle", "cup"])
    assert mapping == {0: 0, 2: 1}


def test_a_name_that_is_not_coco_is_an_error() -> None:
    with pytest.raises(ValueError):
        detect.coco_index(_classes(), ["person", "bicycle"])


def test_remap_keeps_coordinates_and_drops_unmapped_rows() -> None:
    text = "0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.1 0.1\n2 0.3 0.3 0.1 0.1\n"
    assert detect.remap_lines(text, {0: 0, 2: 1}) == "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n"


def test_corners_become_a_clipped_centre_box() -> None:
    assert detect.yolo_line(3, 0.1, 0.2, 0.5, 0.6) == "3 0.300000 0.400000 0.400000 0.400000"
    assert detect.yolo_line(0, -0.1, 0.0, 0.5, 1.2) == "0 0.250000 0.500000 0.500000 1.000000"
    assert detect.yolo_line(0, 0.4, 0.4, 0.4, 0.6) is None


def test_split_is_stable_and_mostly_train() -> None:
    names = [f"img{i}" for i in range(2000)]
    first = [detect.split_of(n) for n in names]
    assert first == [detect.split_of(n) for n in names]
    assert 20 < first.count("val") < 120


def test_open_images_rows_skip_drawings_groups_and_others(tmp_path: Path) -> None:
    csv_path = tmp_path / "boxes.csv"
    head = "ImageID,LabelName,XMin,XMax,YMin,YMax,IsDepiction,IsGroupOf\n"
    rows = [
        "a,/m/door,0.1,0.5,0.1,0.9,0,0",
        "a,/m/man,0.6,0.9,0.2,0.9,0,0",
        "b,/m/door,0.1,0.5,0.1,0.9,1,0",
        "c,/m/door,0.1,0.5,0.1,0.9,0,1",
        "d,/m/tree,0.1,0.5,0.1,0.9,0,0",
    ]
    csv_path.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")
    ids = {"/m/door": "Door", "/m/man": "Man", "/m/tree": "Tree"}
    found = list(
        detect.openimages_rows(csv_path, "test", ids, detect.index_by(_classes(), "openimages"))
    )
    assert [(r.image_id, r.cls) for r in found] == [("a", 2), ("a", 0)]


def test_open_images_are_chosen_for_wanted_classes_only_and_capped() -> None:
    rows = [detect.OiRow(f"d{i}", "test", 2, "") for i in range(5)]
    rows += [detect.OiRow("p", "test", 0, "")]
    chosen = detect.choose_openimages(rows, {2}, 3)
    assert len(chosen) == 3 and "p" not in chosen


def test_yaml_lists_classes_in_order(tmp_path: Path) -> None:
    text = detect.write_yaml(tmp_path, _classes()).read_text(encoding="utf-8")
    assert '  0: "person"\n  1: "cup"\n  2: "door"\n' in text
    assert "train: images/train" in text


def test_objects_json_keeps_old_names_and_adds_new_ones() -> None:
    current = {
        "names": {"person": {"urdu": "بندہ", "transliteration": "banda"}},
        "sizes_m": {"person": 1.65},
        "min_score": 0.4,
        "high_score": 0.6,
    }
    meta = detect.objects_json(_classes(), current, "objects.tflite", "abc", 320)
    assert meta["format"] == "yolo"
    assert meta["labels"] == ["person", "cup", "door"]
    assert meta["names"]["person"]["transliteration"] == "banda"
    assert meta["names"]["door"]["urdu"] == "دروازہ"
    assert "cup" not in meta["names"]
    assert meta["sizes_m"] == {"person": 1.65, "door": 2.0}
    assert meta["model_digest"] == "abc" and meta["input_size"] == 320
    assert meta["input"] == "squash"
    padded = detect.objects_json(_classes(), current, "objects.tflite", "abc", 320, input_way="pad")
    assert padded["input"] == "pad"
