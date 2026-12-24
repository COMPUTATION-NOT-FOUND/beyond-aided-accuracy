"""Backlog P4-08, D-039. Registry T-032. Boxes to crops from VOC and COCO layouts."""

import json
from pathlib import Path

import pytest
from PIL import Image

from roshni_train.boxes import Box, boxes, crop
from roshni_train.intake import IntakeError
from roshni_train.manifest import Manifest


def obj(name: str, box: tuple[int, int, int, int]) -> str:
    x0, y0, x1, y1 = box
    edges = f"<xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x1}</xmax><ymax>{y1}</ymax>"
    return f"<object><name>{name}</name><bndbox>{edges}</bndbox></object>"


VOC = (
    "<annotation><filename>{name}</filename>"
    + obj("Cooking Pot", (10, 10, 110, 90))
    + obj("Spoon", (120, 20, 190, 100))
    + obj("crumb", (1, 1, 5, 5))
    + "</annotation>"
)


def photo(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 120), (90, 140, 200)).save(path)


def test_crop_adds_margin_and_stays_inside() -> None:
    image = Image.new("RGB", (200, 120))
    piece = crop(image, Box(Path("x"), "a", 10, 10, 110, 90))
    assert piece is not None
    assert piece.size == (120, 96)
    edge = crop(image, Box(Path("x"), "a", 0, 0, 200, 120))
    assert edge is not None and edge.size == (200, 120)


def test_tiny_box_is_skipped() -> None:
    assert crop(Image.new("RGB", (50, 50)), Box(Path("x"), "a", 0, 0, 10, 40)) is None


def test_voc_in_sibling_folders(tmp_path: Path) -> None:
    public = tmp_path / "public" / "ds"
    photo(public / "JPEGImages" / "home1.jpg")
    (public / "Annotations").mkdir(parents=True)
    (public / "Annotations" / "home1.xml").write_text(
        VOC.replace("{name}", "home1.jpg"), encoding="utf-8"
    )
    manifest, counts = boxes(public, tmp_path, "dollar_street", Manifest(()), frozenset({"spoon"}))
    assert counts == {"cooking_pot": 1, "unknown": 1}
    pot, spoon = manifest.rows
    assert (pot.label, pot.split, spoon.label, spoon.split) == (
        "cooking_pot",
        "train",
        "unknown",
        "unknown",
    )
    assert pot.group == spoon.group == "dollar_street:home1"
    assert (tmp_path / pot.path).is_file()


def test_coco_layout_and_rerun_adds_nothing(tmp_path: Path) -> None:
    public = tmp_path / "public" / "ds"
    photo(public / "images" / "a.jpg")
    coco = {
        "images": [{"id": 1, "file_name": "images/a.jpg"}],
        "categories": [{"id": 7, "name": "Cup"}],
        "annotations": [{"image_id": 1, "category_id": 7, "bbox": [20, 20, 60, 60]}],
    }
    (public / "labels.json").write_text(json.dumps(coco), encoding="utf-8")
    once, counts = boxes(public, tmp_path, "ds", Manifest(()))
    assert counts == {"cup": 1}
    twice, again = boxes(public, tmp_path, "ds", once)
    assert twice == once
    assert again == {}


def test_no_annotations_is_an_error(tmp_path: Path) -> None:
    photo(tmp_path / "a.jpg")
    with pytest.raises(IntakeError, match="no Supervisely, Pascal VOC or COCO"):
        boxes(tmp_path, tmp_path, "ds", Manifest(()))


def test_cli_intake_boxes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from roshni_train.cli import main

    public = tmp_path / "public" / "ds"
    photo(public / "home1.jpg")
    (public / "home1.xml").write_text(VOC.replace("{name}", "home1.jpg"), encoding="utf-8")
    args = ["intake", "boxes", str(public), "--root", str(tmp_path), "--source", "ds"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "cooking_pot: 1 crops" in out
    assert "spoon: 1 crops" in out


def test_holdout_pick_is_repeatable_and_keeps_person() -> None:
    from roshni_train.boxes import pick_holdout

    labels = {"person", "cup", "spoon", "chair", "bed"}
    picked = pick_holdout(labels, 2, seed=1)
    assert len(picked) == 2
    assert "person" not in picked
    assert picked == pick_holdout(labels, 2, seed=1)
    assert pick_holdout({"person", "cup"}, 5) == {"cup"}


def test_cli_holdout_count_writes_the_list(tmp_path: Path) -> None:
    from roshni_train.cli import main

    public = tmp_path / "public" / "ds"
    photo(public / "home1.jpg")
    (public / "home1.xml").write_text(VOC.replace("{name}", "home1.jpg"), encoding="utf-8")
    args = ["intake", "boxes", str(public), "--root", str(tmp_path), "--source", "ds"]
    assert main([*args, "--holdout-count", "1"]) == 0
    held = (tmp_path / "ds_holdout.txt").read_text(encoding="utf-8").split()
    assert len(held) == 1
    assert held[0] in {"cooking_pot", "spoon", "crumb"}


def test_supervisely_layout(tmp_path: Path) -> None:
    public = tmp_path / "public" / "ds"
    photo(public / "Objects__cooking-pots" / "img" / "abc.jpg")
    (public / "meta.json").write_text('{"classes": []}', encoding="utf-8")
    ann = {
        "objects": [
            {
                "geometryType": "rectangle",
                "classTitle": "Cooking pot",
                "points": {"exterior": [[110, 90], [10, 10]], "interior": []},
            },
            {"geometryType": "polygon", "classTitle": "Rug", "points": {"exterior": []}},
        ]
    }
    (public / "Objects__cooking-pots" / "ann").mkdir()
    (public / "Objects__cooking-pots" / "ann" / "abc.jpg.json").write_text(
        json.dumps(ann), encoding="utf-8"
    )
    manifest, counts = boxes(public, tmp_path, "dollar_street", Manifest(()))
    assert counts == {"cooking_pot": 1}
    assert manifest.rows[0].group == "dollar_street:abc"


def test_label_table_merges_and_refuses(tmp_path: Path) -> None:
    from roshni_train.boxes import labels_in, read_relabel

    table = tmp_path / "labels.csv"
    table.write_text("from,to\ncooking_pot,pot\nspoon,unknown\n", encoding="utf-8")
    relabel = read_relabel(table)
    public = tmp_path / "public" / "ds"
    photo(public / "home1.jpg")
    (public / "home1.xml").write_text(VOC.replace("{name}", "home1.jpg"), encoding="utf-8")
    assert labels_in(public, relabel) == {"pot", "crumb"}
    manifest, counts = boxes(public, tmp_path, "ds", Manifest(()), relabel=relabel)
    assert counts == {"pot": 1, "unknown": 1}
    assert {(r.label, r.split) for r in manifest.rows} == {("pot", "train"), ("unknown", "unknown")}


def test_skip_drops_the_box(tmp_path: Path) -> None:
    from roshni_train.boxes import labels_in

    relabel = {"spoon": "skip", "crumb": "skip"}
    public = tmp_path / "public" / "ds"
    photo(public / "home1.jpg")
    (public / "home1.xml").write_text(VOC.replace("{name}", "home1.jpg"), encoding="utf-8")
    assert labels_in(public, relabel) == {"cooking_pot"}
    manifest, counts = boxes(public, tmp_path, "ds", Manifest(()), relabel=relabel)
    assert counts == {"cooking_pot": 1}
    assert [r.label for r in manifest.rows] == ["cooking_pot"]


def test_dollar_street_table_is_well_formed() -> None:
    from roshni_train.boxes import read_relabel

    table = read_relabel(Path(__file__).parent.parent / "tables" / "everyday_labels.csv")
    assert table["kids_bed"] == "bed"
    assert table["teeth"] == "other"
    assert table["cutlery"] == "cooking_utensils"
    assert all(k == k.lower() and " " not in k for k in table)
    assert not set(table) & set(table.values())


def test_rerun_reuses_crops_on_disk(tmp_path: Path) -> None:
    public = tmp_path / "public" / "ds"
    photo(public / "home1.jpg")
    (public / "home1.xml").write_text(VOC.replace("{name}", "home1.jpg"), encoding="utf-8")
    first, _ = boxes(public, tmp_path, "ds", Manifest(()))
    (public / "home1.jpg").write_bytes(b"not an image, decoding it would fail")
    again, counts = boxes(public, tmp_path, "ds", Manifest(()), frozenset({"spoon"}))
    assert counts == {"cooking_pot": 1, "unknown": 1}
    assert [r.path for r in again.rows] == [r.path for r in first.rows]
