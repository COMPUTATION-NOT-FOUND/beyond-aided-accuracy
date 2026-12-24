"""Object boxes to cropped training images. Backlog P4-08, D-039.

Dollar Street photos show a whole room. The Humans in the Loop release marks each object
with a box, so each box is cut out, with a margin, as its own image. That is closer to
what a blind user points the phone at. Crops of one photo share a group so they never sit
in two splits.

Three annotation formats are read, found by looking at the folder.

    Supervisely  meta.json at the top, <class>/ann/<photo>.json beside <class>/img/<photo>,
                 the format the Dollar Street download came in on 2026-10-02
    Pascal VOC   one XML file per photo, <object><name> and <bndbox>
    COCO         one JSON file with images, annotations and categories

Boxes smaller than MIN_SIDE pixels are skipped, they are too small to learn from. A label
table merges variants of one thing and sends things that are not objects to unknown,
training/tables/everyday_labels.csv for Dollar Street.
"""

from __future__ import annotations

import csv
import json
import random
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from roshni_train.intake import IMAGE_SUFFIXES, IntakeError, plain_label
from roshni_train.manifest import UNKNOWN, Manifest, Row

MARGIN = 0.10
MIN_SIDE = 32


@dataclass(frozen=True)
class Box:
    image: Path
    label: str
    left: float
    top: float
    right: float
    bottom: float


def voc_boxes(folder: Path) -> Iterator[Box]:
    for xml in sorted(folder.rglob("*.xml")):
        root = ET.parse(xml).getroot()
        name = root.findtext("filename") or ""
        image = find_image(folder, name) if name else None
        if image is None:
            same_stem = (xml.with_suffix(s) for s in IMAGE_SUFFIXES)
            image = next((c for c in same_stem if c.is_file()), None)
        if image is None:
            continue
        for obj in root.iter("object"):
            box = obj.find("bndbox")
            label = obj.findtext("name")
            if box is None or not label:
                continue
            yield Box(
                image,
                label,
                float(box.findtext("xmin") or 0),
                float(box.findtext("ymin") or 0),
                float(box.findtext("xmax") or 0),
                float(box.findtext("ymax") or 0),
            )


def coco_boxes(annotations: Path) -> Iterator[Box]:
    data = json.loads(annotations.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in data["categories"]}
    images = {i["id"]: i["file_name"] for i in data["images"]}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        image = find_image(annotations.parent, images[a["image_id"]])
        if image is not None:
            yield Box(image, names[a["category_id"]], x, y, x + w, y + h)


def supervisely_boxes(folder: Path) -> Iterator[Box]:
    """Rectangles from <class>/ann/<photo>.json, photos in the sibling img folder."""
    for ann in sorted(folder.glob("*/ann/*.json")):
        image = ann.parent.parent / "img" / ann.name.removesuffix(".json")
        if not image.is_file():
            continue
        data = json.loads(ann.read_text(encoding="utf-8"))
        for obj in data.get("objects", []):
            if obj.get("geometryType") != "rectangle":
                continue
            (x0, y0), (x1, y1) = obj["points"]["exterior"]
            yield Box(image, obj["classTitle"], min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def find_image(folder: Path, file_name: str) -> Path | None:
    direct = folder / file_name
    if direct.is_file():
        return direct
    return next(folder.rglob(Path(file_name).name), None)


def detect(folder: Path) -> Iterator[Box]:
    """Supervisely when meta.json and ann folders exist, then COCO, then VOC."""
    if (folder / "meta.json").is_file() and next(folder.glob("*/ann/*.json"), None) is not None:
        return supervisely_boxes(folder)
    for candidate in sorted(folder.rglob("*.json")):
        try:
            head = json.loads(candidate.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(head, dict) and {"images", "annotations", "categories"} <= head.keys():
            return coco_boxes(candidate)
    if next(folder.rglob("*.xml"), None) is not None:
        return voc_boxes(folder)
    raise IntakeError(f"{folder} has no Supervisely, Pascal VOC or COCO annotations")


def read_relabel(path: Path | None) -> dict[str, str]:
    """A from,to table. `to` is another label to merge into, unknown to refuse it, or skip.

    Skip drops the box altogether. A public set's labels that are neither ours nor fit to
    be refused, such as a dish or a coin, are skipped so they never become a new class
    and never move the reject threshold.
    """
    if path is None:
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {r["from"].strip(): r["to"].strip() for r in csv.DictReader(f)}


def labels_in(source_dir: Path, relabel: dict[str, str] | None = None) -> set[str]:
    """Every class label in the annotations after the table, unknown left out."""
    table = relabel or {}
    labels = {plain_label(b.label) for b in detect(source_dir)}
    return {table.get(x, x) for x in labels if x is not None} - {UNKNOWN, SKIP}


KEEP = frozenset({"person"})
SKIP = "skip"


def pick_holdout(labels: set[str], count: int, seed: int = 0) -> frozenset[str]:
    """`count` labels chosen by seed to be unknowns, never the person class, D-038."""
    candidates = sorted(labels - KEEP)
    return frozenset(random.Random(seed).sample(candidates, min(count, len(candidates))))


def crop(image: Image.Image, box: Box, margin: float = MARGIN) -> Image.Image | None:
    w, h = box.right - box.left, box.bottom - box.top
    if w < MIN_SIDE or h < MIN_SIDE:
        return None
    left = max(0, int(box.left - w * margin))
    top = max(0, int(box.top - h * margin))
    right = min(image.width, int(box.right + w * margin))
    bottom = min(image.height, int(box.bottom + h * margin))
    return image.crop((left, top, right, bottom))


def boxes(
    source_dir: Path,
    root: Path,
    source: str,
    existing: Manifest,
    holdout: frozenset[str] = frozenset(),
    relabel: dict[str, str] | None = None,
    found: Iterable[Box] | None = None,
) -> tuple[Manifest, dict[str, int]]:
    """Crop every box into `<root>/crops/<source>`. Returns rows and counts.

    Boxes come from the annotations under `source_dir`, or from `found` when a reader
    outside this module has already turned them into pixel boxes, as Open Images does.
    """
    out_dir = root / "crops" / source
    out_dir.mkdir(parents=True, exist_ok=True)
    known = {r.path for r in existing.rows}
    rows = list(existing.rows)
    counts: dict[str, int] = {}
    opened: tuple[Path, Image.Image] | None = None
    table = relabel or {}
    for n, box in enumerate(detect(source_dir) if found is None else found):
        label = plain_label(box.label)
        if label is None:
            continue
        label = table.get(label, label)
        if label == SKIP:
            continue
        relative = f"crops/{source}/{box.image.stem}_{n:06d}.jpg"
        if relative in known:
            continue
        if box.right - box.left < MIN_SIDE or box.bottom - box.top < MIN_SIDE:
            continue
        # A crop already on disk is reused, so a rerun with a new holdout or label table
        # costs reading the annotations, not decoding every photo again.
        if not (root / relative).is_file():
            if opened is None or opened[0] != box.image:
                with Image.open(box.image) as raw:
                    opened = (box.image, ImageOps.exif_transpose(raw).convert("RGB"))
            piece = crop(opened[1], box)
            if piece is None:
                continue
            piece.save(root / relative, quality=90)
        unknown = label in holdout or label == UNKNOWN
        key = UNKNOWN if unknown else label
        group = f"{source}:{box.image.stem}"
        rows.append(
            Row(relative, key, "normal", UNKNOWN if unknown else "train", False, source, group)
        )
        counts[key] = counts.get(key, 0) + 1
    return Manifest(tuple(rows)), counts
