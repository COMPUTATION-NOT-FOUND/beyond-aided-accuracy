"""The Around me detector, YOLO11n retrained on our own class list. Plan of 2026-10-25.

EfficientDet Lite0 on COCO, D-058, missed things, was slow on the phone and knew no door,
stairs, tap or rickshaw. This module builds one YOLO dataset from three public sets, trains
Ultralytics YOLO11n on it, exports a float TFLite file whose NMS runs in the app, and writes the
objects.json the app reads with `"format": "yolo"`.

training/tables/detect_classes.csv lists every class with its names in each set.

    COCO 2017       YOLO label files from Ultralytics, remapped to our indexes
    Objects365      two parts of the train split, labels streamed from its large JSON
    Open Images V7  validation and test boxes, only images that hold a class COCO lacks

Every set labels only its own classes. Each table row therefore names the class in every
set that has it, so a person in an Objects365 photo is labelled person and not taught as
background. Images are hard links into the dataset folder, so they take no extra space.
Urdu names and sizes for COCO classes come from the current objects.json, the table holds
them for the new classes, D-063 and D-064.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEP = "|"
VAL_PERCENT = 3
COCO_SPLITS = {"train2017": "train", "val2017": "val"}
O365_JSON = "zhiyuan_objv2_train.json"
# Open Images classes only come in for what COCO lacks, capped so window does not swamp the rest.
OI_IMAGES_PER_CLASS = 1500
OI_MIN_SIDE = 0.02


@dataclass(frozen=True)
class DetectClass:
    label: str
    coco: tuple[str, ...]
    objects365: tuple[str, ...]
    openimages: tuple[str, ...]
    urdu: str
    transliteration: str
    size_m: float | None


def _names(cell: str) -> tuple[str, ...]:
    return tuple(n.strip() for n in cell.split(SEP) if n.strip())


def read_classes(path: Path) -> list[DetectClass]:
    with path.open(encoding="utf-8", newline="") as f:
        return [
            DetectClass(
                r["label"].strip(),
                _names(r["coco"]),
                _names(r["objects365"]),
                _names(r["openimages"]),
                r["urdu"].strip(),
                r["transliteration"].strip(),
                float(r["size_m"]) if r["size_m"].strip() else None,
            )
            for r in csv.DictReader(f)
        ]


def index_by(classes: list[DetectClass], source: str) -> dict[str, int]:
    """Source class name to our class index, for one of coco, objects365 or openimages."""
    out: dict[str, int] = {}
    for i, c in enumerate(classes):
        for name in getattr(c, source):
            if name in out:
                raise ValueError(f"{source} name {name} is listed twice")
            out[name] = i
    return out


def coco_index(classes: list[DetectClass], coco_names: list[str]) -> dict[int, int]:
    """COCO class number to ours. COCO classes left out of the table are dropped."""
    by_name = index_by(classes, "coco")
    unknown = set(by_name) - set(coco_names)
    if unknown:
        raise ValueError(f"not COCO names: {sorted(unknown)}")
    return {i: by_name[n] for i, n in enumerate(coco_names) if n in by_name}


def remap_lines(text: str, mapping: dict[int, int]) -> str:
    """A YOLO label file with class numbers mapped and dropped classes removed."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 5 and int(parts[0]) in mapping:
            out.append(" ".join([str(mapping[int(parts[0])]), *parts[1:]]))
    return "".join(f"{line}\n" for line in out)


def yolo_line(cls: int, x0: float, y0: float, x1: float, y1: float) -> str | None:
    """One YOLO row from corner fractions, clipped to the image. None for an empty box."""
    x0, x1 = max(0.0, min(x0, x1)), min(1.0, max(x0, x1))
    y0, y1 = max(0.0, min(y0, y1)), min(1.0, max(y0, y1))
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def split_of(key: str) -> str:
    """A stable train or val split by name, so rebuilding gives the same split."""
    bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    return "val" if bucket < VAL_PERCENT else "train"


def _place(image: Path, out: Path, split: str, name: str, lines: Iterable[str]) -> None:
    """Hard link the image and write its label file. Falls back to a copy across drives."""
    images = out / "images" / split
    labels = out / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    target = images / f"{name}{image.suffix.lower()}"
    if not target.exists():
        try:
            os.link(image, target)
        except OSError:
            target.write_bytes(image.read_bytes())
    (labels / f"{name}.txt").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def build_coco(coco_root: Path, out: Path, mapping: dict[int, int]) -> dict[str, int]:
    """COCO train and val with our class numbers. Returns images placed per split."""
    placed: dict[str, int] = defaultdict(int)
    for source, split in COCO_SPLITS.items():
        for label in sorted((coco_root / "labels" / source).glob("*.txt")):
            image = coco_root / "images" / source / f"{label.stem}.jpg"
            if not image.is_file():
                continue
            text = remap_lines(label.read_text(encoding="utf-8"), mapping)
            _place(image, out, split, f"coco_{label.stem}", text.splitlines())
            placed[split] += 1
    return dict(placed)


def _o365_items(path: Path, prefix: str) -> Iterator[dict[str, Any]]:
    import ijson

    with path.open("rb") as f:
        yield from ijson.items(f, prefix, use_float=True)


def build_objects365(o365_root: Path, out: Path, mapping: dict[str, int]) -> dict[str, int]:
    """Objects365 images that are on disk, labels streamed from the JSON in three passes."""
    labels_json = o365_root / O365_JSON
    on_disk = {p.name: p for p in (o365_root / "images").rglob("*.jpg")}
    ours = {
        c["id"]: mapping[c["name"]]
        for c in _o365_items(labels_json, "categories.item")
        if c["name"] in mapping
    }
    images: dict[int, tuple[Path, int, int]] = {}
    for im in _o365_items(labels_json, "images.item"):
        path = on_disk.get(Path(im["file_name"]).name)
        if path is not None:
            images[im["id"]] = (path, im["width"], im["height"])
    lines: dict[int, list[str]] = defaultdict(list)
    for a in _o365_items(labels_json, "annotations.item"):
        image = images.get(a["image_id"])
        cls = ours.get(a["category_id"])
        if image is None or cls is None or a.get("iscrowd", 0):
            continue
        _, w, h = image
        x, y, bw, bh = a["bbox"]
        line = yolo_line(cls, x / w, y / h, (x + bw) / w, (y + bh) / h)
        if line is not None:
            lines[a["image_id"]].append(line)
    placed: dict[str, int] = defaultdict(int)
    for image_id, (path, _, _) in images.items():
        split = split_of(path.name)
        _place(path, out, split, f"o365_{path.stem}", lines.get(image_id, []))
        placed[split] += 1
    return dict(placed)


@dataclass(frozen=True)
class OiRow:
    image_id: str
    split: str
    cls: int
    line: str


def openimages_rows(
    box_csv: Path, split: str, ids: dict[str, str], mapping: dict[str, int]
) -> Iterator[OiRow]:
    """Usable Open Images boxes in our classes. Drawings and group boxes are left out."""
    with box_csv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            name = ids.get(r["LabelName"])
            if name not in mapping or r["IsDepiction"] != "0" or r["IsGroupOf"] != "0":
                continue
            x0, x1, y0, y1 = (float(r[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
            if x1 - x0 < OI_MIN_SIDE or y1 - y0 < OI_MIN_SIDE:
                continue
            line = yolo_line(mapping[name], x0, y0, x1, y1)
            if line is not None:
                yield OiRow(r["ImageID"], split, mapping[name], line)


def choose_openimages(rows: list[OiRow], wanted: set[int], per_class: int) -> set[str]:
    """Images holding a wanted class, at most per_class images each, in a stable order."""
    by_class: dict[int, list[str]] = defaultdict(list)
    for r in rows:
        if r.cls in wanted:
            by_class[r.cls].append(r.image_id)
    chosen: set[str] = set()
    for cls in sorted(by_class):
        ids = sorted(set(by_class[cls]), key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        chosen.update(ids[:per_class])
    return chosen


def build_openimages(
    meta: Path, image_dir: Path, out: Path, classes: list[DetectClass]
) -> dict[str, int]:
    """Open Images photos of the classes COCO lacks, every mapped box in them labelled."""
    from roshni_train import openimages

    ids = openimages.class_names(meta / "oidv7-class-descriptions-boxable.csv")
    mapping = index_by(classes, "openimages")
    rows = [
        *openimages_rows(meta / "validation-annotations-bbox.csv", "validation", ids, mapping),
        *openimages_rows(meta / "test-annotations-bbox.csv", "test", ids, mapping),
    ]
    wanted = {i for i, c in enumerate(classes) if not c.coco and c.openimages}
    chosen = choose_openimages(rows, wanted, OI_IMAGES_PER_CLASS)
    split_by_id = {r.image_id: r.split for r in rows}
    fetch = [openimages.OiImage(i, split_by_id[i], "", "", "", "", "") for i in sorted(chosen)]
    paths = openimages.download(fetch, image_dir)
    lines: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r.image_id in paths:
            lines[r.image_id].append(r.line)
    placed: dict[str, int] = defaultdict(int)
    for image_id, path in sorted(paths.items()):
        split = split_of(image_id)
        _place(path, out, split, f"oi_{image_id}", lines[image_id])
        placed[split] += 1
    return dict(placed)


def write_yaml(out: Path, classes: list[DetectClass]) -> Path:
    """The Ultralytics dataset file. Paths are absolute so training runs from anywhere."""
    names = "".join(f"  {i}: {json.dumps(c.label)}\n" for i, c in enumerate(classes))
    text = (
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}"
    )
    path = out / "data.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def objects_json(
    classes: list[DetectClass],
    current: dict[str, Any],
    file: str,
    digest: str,
    input_size: int,
    model_text: str | None = None,
    input_way: str = "squash",
) -> dict[str, Any]:
    """The app's metadata for the new model. input_way "pad" asks the app to centre the frame
    on grey instead of stretching it, D-101. Names and sizes carry over from the current
    objects.json, and the table supplies them for new classes. Cut points stay provisional."""
    names: dict[str, Any] = {}
    sizes: dict[str, float] = {}
    for c in classes:
        old = current.get("names", {}).get(c.label)
        if c.urdu:
            names[c.label] = {"urdu": c.urdu, "transliteration": c.transliteration}
        elif old is not None:
            names[c.label] = old
        size = c.size_m if c.size_m is not None else current.get("sizes_m", {}).get(c.label)
        if size is not None:
            sizes[c.label] = size
    return {
        "file": file,
        "model_digest": digest,
        "model": model_text
        or "YOLO11n, Ultralytics, retrained on COCO 2017, Objects365 and Open Images V7 "
        "with training/tables/detect_classes.csv. TFLite float32, NMS in the app, D-070.",
        "format": "yolo",
        "accelerator": "cpu",
        "input_size": input_size,
        "input": input_way,
        "outputs": ["one row per candidate, left top right bottom fractions, score, class"],
        "min_score": current.get("min_score", 0.4),
        "high_score": current.get("high_score", 0.6),
        "score_note": "Provisional cuts, not calibrated on our photos.",
        "labels": [c.label for c in classes],
        "names": names,
        "sizes_m": sizes,
        "vertical_fov_deg": current.get("vertical_fov_deg", 60),
        "size_note": current.get("size_note", ""),
    }


def train(
    data: Path,
    project: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    optimizer: str = "SGD",
    workers: int = 2,
    name: str = "detect",
    weights: str = "yolo11n.pt",
    lr0: float = 0.01,
    patience: int = 15,
) -> Path:  # pragma: no cover
    """Fine tunes YOLO11n on the GPU from `weights`. Returns the best weights.

    SGD, not Ultralytics' automatic choice, which picked its Muon optimiser and ran this
    15 GB machine out of memory on 2026-10-26. The project path is made absolute, because
    Ultralytics nests a relative one under runs/detect.
    """
    from ultralytics.models import YOLO

    project = project.resolve()
    model = YOLO(weights)
    model.train(
        data=str(data),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=workers,
        optimizer=optimizer,
        lr0=lr0,
        project=str(project),
        name=name,
        exist_ok=True,
        patience=patience,
    )
    return project / name / "weights" / "best.pt"


def export(weights: Path, data: Path, imgsz: int) -> Path:  # pragma: no cover
    """Float TFLite through litert-torch, Linux only. Returns the file.

    Ultralytics 8.4 writes channels first and drops `nms=True` for TFLite, and its int8
    step ran out of memory under WSL, D-070. So the model is wrapped here instead. In,
    the app's 0 to 1 image as rows, columns, channels. Out, one row per candidate box,
    left, top, right, bottom as fractions, best class score, class index. NMS runs in
    the app, `YoloRows.decode`. `data` is kept for a later int8 calibration.
    """
    import litert_torch
    import torch
    from ultralytics.models import YOLO

    del data
    net = YOLO(str(weights)).model.fuse().eval()  # type: ignore[union-attr]

    class Rows(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = net

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            out = self.net(image.permute(0, 3, 1, 2))
            grid = out[0] if isinstance(out, (tuple, list)) else out  # 1, 4 + classes, anchors
            cx, cy, w, h = (grid[:, i] / imgsz for i in range(4))
            if grid.shape[1] == 5:  # one class, and the converter cannot lower max over one row
                score, index = grid[:, 4], torch.zeros_like(grid[:, 4])
            else:
                score, best = grid[:, 4:].max(dim=1)
                index = best.float()
            rows = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score, index]
            return torch.stack(rows, dim=-1)

    out = Path(weights).with_name("objects_float.tflite")
    sample = (torch.zeros(1, imgsz, imgsz, 3),)
    litert_torch.convert(Rows().eval(), sample).export(str(out))
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
