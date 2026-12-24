"""D-050. Registry T-035. Open Images selection, download fallback and crops, offline."""

import csv
from pathlib import Path

from PIL import Image

from roshni_train.boxes import boxes
from roshni_train.manifest import Manifest
from roshni_train.openimages import (
    OiBox,
    OiImage,
    boxes_in,
    class_names,
    download,
    image_index,
    read_table,
    select,
    to_boxes,
    upright,
    write_credits,
)

BOX_FIELDS = ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax"]
FLAGS = ["IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside"]


def write_meta(tmp: Path) -> Path:
    meta = tmp / "meta"
    meta.mkdir()
    (meta / "classes.csv").write_text(
        "/m/cup,Coffee cup\n/m/dog,Dog\n/m/man,Man\n/m/gtr,Guitar\n/m/tw,Tableware\n/m/kite,Kite\n",
        encoding="utf-8",
    )
    (meta / "table.csv").write_text(
        "display_name,to\nCoffee cup,cup\nDog,pet\nMan,person\nGuitar,unknown\nTableware,skip\n",
        encoding="utf-8",
    )
    rows = [
        ("a", "/m/cup", (0.1, 0.5, 0.1, 0.5), "0", "0"),
        ("a", "/m/kite", (0.5, 0.9, 0.5, 0.9), "0", "0"),
        ("b", "/m/dog", (0.0, 1.0, 0.0, 1.0), "0", "0"),
        ("b", "/m/cup", (0.1, 0.12, 0.1, 0.5), "0", "0"),
        ("c", "/m/man", (0.2, 0.8, 0.1, 0.9), "0", "0"),
        ("c", "/m/gtr", (0.2, 0.6, 0.2, 0.6), "0", "0"),
        ("d", "/m/tw", (0.2, 0.6, 0.2, 0.6), "0", "0"),
        ("d", "/m/cup", (0.2, 0.6, 0.2, 0.6), "0", "1"),
        ("d", "/m/dog", (0.2, 0.6, 0.2, 0.6), "1", "0"),
    ]
    with (meta / "boxes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(BOX_FIELDS + FLAGS)
        for image, label, (x0, x1, y0, y1), group, depiction in rows:
            w.writerow([image, "human", label, 1, x0, x1, y0, y1, 0, 0, group, depiction, 0])
    header = ["ImageID", "Subset", "OriginalLandingURL", "License", "Author"]
    with (meta / "images.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([*header, "Thumbnail300KURL", "Rotation"])
        for image, rotation in (("a", "0.0"), ("b", ""), ("c", "0"), ("d", "90.0")):
            land = f"land/{image}"
            w.writerow([image, "validation", land, "cc-by", f"au {image}", f"t/{image}", rotation])
    return meta


def found(meta: Path) -> list[OiBox]:
    names = class_names(meta / "classes.csv")
    table = read_table(meta / "table.csv")
    return list(boxes_in(meta / "boxes.csv", "validation", names, table))


def test_boxes_keep_real_objects_and_map_targets(tmp_path: Path) -> None:
    got = [(b.image_id, b.target, b.source_class) for b in found(write_meta(tmp_path))]
    assert got == [
        ("a", "cup", "Coffee cup"),
        ("a", "other", "Kite"),
        ("b", "pet", "Dog"),
        ("c", "person", "Man"),
        ("c", "unknown", "Guitar"),
    ]


def test_select_caps_each_label_and_is_repeatable() -> None:
    many = [OiBox("validation", f"i{n}", "cup", "Coffee cup", 0, 1, 0, 1) for n in range(10)]
    kites = [OiBox("validation", f"k{n}", "other", "Kite", 0, 1, 0, 1) for n in range(10)]
    vans = [OiBox("validation", f"v{n}", "other", "Van", 0, 1, 0, 1) for n in range(10)]
    out = select(many + kites + vans, 3, 3, 4, 6, 2, seed=1)
    assert sum(b.target == "cup" for b in out) == 3
    other = [b for b in out if b.target == "other"]
    assert len(other) == 6
    assert sum(b.source_class == "Kite" for b in other) <= 4
    assert out == select(many + kites + vans, 3, 3, 4, 6, 2, seed=1)


def test_index_and_rotation(tmp_path: Path) -> None:
    index = image_index(write_meta(tmp_path) / "images.csv", {"a", "b", "d"})
    assert set(index) == {"a", "b", "d"}
    assert upright(index["a"]) and upright(index["b"])
    assert not upright(index["d"])


def jpeg_bytes(size: tuple[int, int] = (200, 100)) -> bytes:
    from io import BytesIO

    import numpy as np

    noise = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    out = BytesIO()
    Image.fromarray(noise).save(out, format="JPEG")
    return out.getvalue()


def test_download_falls_back_to_the_bucket_and_keeps_files(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        if url.startswith("t/b"):
            raise OSError("gone")
        return jpeg_bytes()

    images = [
        OiImage("a", "validation", "t/a", "0", "cc", "x", "l"),
        OiImage("b", "validation", "t/b", "0", "cc", "y", "l"),
    ]
    paths = download(images, tmp_path / "img", fetch, workers=2)
    assert set(paths) == {"a", "b"}
    assert any(u.endswith("/validation/b.jpg") for u in calls)
    calls.clear()
    download(images, tmp_path / "img", fetch, workers=2)
    assert calls == []


def test_crops_from_normalised_boxes(tmp_path: Path) -> None:
    (tmp_path / "img").mkdir()
    (tmp_path / "img" / "a.jpg").write_bytes(jpeg_bytes((400, 200)))
    chosen = [OiBox("validation", "a", "cup", "Coffee cup", 0.1, 0.5, 0.1, 0.9)]
    pixel = list(to_boxes(chosen, {"a": tmp_path / "img" / "a.jpg"}))
    assert (pixel[0].left, pixel[0].top, pixel[0].right, pixel[0].bottom) == (40, 20, 200, 180)
    manifest, counts = boxes(tmp_path, tmp_path, "open_images", Manifest(()), found=pixel)
    assert counts == {"cup": 1}
    assert manifest.rows[0].source == "open_images"


def test_credits_list_author_and_licence(tmp_path: Path) -> None:
    images = {"a": OiImage("a", "validation", "t", "0", "cc-by", "Ann", "land/a")}
    out = tmp_path / "credits.csv"
    write_credits(images, {"a": tmp_path / "a.jpg"}, out)
    assert out.read_text(encoding="utf-8").splitlines()[1] == "a,Ann,cc-by,land/a"
