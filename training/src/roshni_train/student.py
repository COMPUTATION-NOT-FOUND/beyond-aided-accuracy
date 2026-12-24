"""The y26 student detector's dataset, D-097, 2026-11-14.

A tester found the 98 class home detector too broad for a student. This builds a 10 class
set from tables/student_detect.csv:

    eight Roboflow VOC zips   one school item each, their test splits kept as held-out test
    the base detect set       remapped, student items kept, person and other capped
    home26 pseudo labels      each Roboflow set labels only its own item, so a laptop photo
                              may hold an unlabelled phone or person. home26 fills those in.

tables/student_classes.csv maps each source label to a target class or to skip. A label the
table lacks stops the build, so no class is dropped silently. Every base class the table
lacks becomes other.
"""

from __future__ import annotations

import csv
import hashlib
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from roshni_train import boxes, detect

OTHER = "other"
PERSON = "person"
SKIP = "skip"
BASE = "base"
TEST_PERCENT = 8
CAPS = {"items": 25_000, PERSON: 8_000, OTHER: 15_000}
VAL_SHARE = 0.04
PSEUDO_SCORE = 0.5
PSEUDO_OVERLAP = 0.3
PSEUDO_SKIP = frozenset({OTHER, "stationery"})

Corners = tuple[float, float, float, float]


def source_key(zip_name: str) -> str:
    """The first word of a Roboflow zip name, the table's source column."""
    return re.split(r"[\s._-]", Path(zip_name).name, maxsplit=1)[0].lower()


def read_map(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["source"].strip()][r["label"].strip().lower()] = r["target"].strip()
    return dict(out)


def _bucket(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100


def split_for(relative: str, has_test: bool) -> str:
    """Roboflow's own split from the folder name. A set with no test split gives 8% by name."""
    parts = [p.lower() for p in Path(relative).parts[:-1]]
    if "test" in parts:
        return "test"
    if "valid" in parts or "val" in parts:
        return "val"
    if not has_test and _bucket(relative) < TEST_PERCENT:
        return "test"
    return "train"


def voc_rows(
    found: Iterable[boxes.Box], size: tuple[int, int], labels: dict[str, str], index: dict[str, int]
) -> list[str]:
    """YOLO rows for one image's VOC boxes. Skipped labels are left out."""
    width, height = size
    rows = []
    for b in found:
        target = labels.get(b.label.strip().lower())
        if target is None:
            raise ValueError(f"label {b.label!r} is not in the student table")
        if target == SKIP:
            continue
        line = detect.yolo_line(
            index[target], b.left / width, b.top / height, b.right / width, b.bottom / height
        )
        if line is not None:
            rows.append(line)
    return rows


def base_mapping(
    base_names: list[str], labels: dict[str, str], index: dict[str, int]
) -> dict[int, int]:
    """Every base class number to a student class number. Unlisted classes become other."""
    return {i: index[labels.get(name, OTHER)] for i, name in enumerate(base_names)}


def kind_of(text: str, index: dict[str, int]) -> str | None:
    """items when any school item is in view, else person, else other. None for no boxes."""
    found = {int(line.split()[0]) for line in text.splitlines() if line.strip()}
    if not found:
        return None
    if found - {index[PERSON], index[OTHER]}:
        return "items"
    return PERSON if index[PERSON] in found else OTHER


def capped(names: list[str], cap: int) -> list[str]:
    """A stable choice of at most `cap` names, the same on every rebuild."""
    return sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())[:cap]


def corners(line: str) -> Corners:
    _, cx, cy, w, h = (float(v) for v in line.split())
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def iou(a: Corners, b: Corners) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def add_pseudo(lines: list[str], found: Iterable[tuple[int, float, Corners]]) -> list[str]:
    """Adds home26 boxes that are sure and lie on no labelled box."""
    out = list(lines)
    for cls, score, box in found:
        if score < PSEUDO_SCORE:
            continue
        if all(iou(box, corners(line)) < PSEUDO_OVERLAP for line in out):
            row = detect.yolo_line(cls, *box)
            if row is not None:
                out.append(row)
    return out


def extract(zip_path: Path, root: Path) -> Path:
    """Unpacks once into root/<source key>. A marker file shows a finished unpack."""
    folder = root / source_key(zip_path.name)
    marker = folder / ".done"
    if not marker.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(folder)
        marker.write_text(zip_path.name, encoding="utf-8")
    return folder


def build_roboflow(
    folder: Path, key: str, out: Path, labels: dict[str, str], index: dict[str, int]
) -> Counter[str]:
    """One unpacked Roboflow set into the dataset. Returns images placed per split."""
    from PIL import Image

    by_image: dict[Path, list[boxes.Box]] = defaultdict(list)
    for b in boxes.voc_boxes(folder):
        by_image[b.image].append(b)
    has_test = (folder / "test").is_dir()
    counts: Counter[str] = Counter()
    for image, found in sorted(by_image.items()):
        relative = image.relative_to(folder).as_posix()
        with Image.open(image) as im:
            size = im.size
        rows = voc_rows(found, size, labels, index)
        if not rows:
            continue
        split = split_for(relative, has_test)
        name = f"{key}_{hashlib.sha256(relative.encode()).hexdigest()[:12]}"
        detect._place(image, out, split, name, rows)
        counts[split] += 1
    return counts


def build_base(
    base: Path, out: Path, mapping: dict[int, int], index: dict[str, int], caps: dict[str, int]
) -> Counter[str]:
    """The base detect set remapped. School items kept up to a cap, person and other capped."""
    counts: Counter[str] = Counter()
    for split in ("train", "val"):
        share = 1.0 if split == "train" else VAL_SHARE
        groups: dict[str, list[str]] = defaultdict(list)
        texts: dict[str, str] = {}
        for label in (base / "labels" / split).glob("*.txt"):
            text = detect.remap_lines(label.read_text(encoding="utf-8"), mapping)
            kind = kind_of(text, index)
            if kind is not None:
                groups[kind].append(label.stem)
                texts[label.stem] = text
        images = {p.stem: p for p in (base / "images" / split).iterdir()}
        for kind, stems in groups.items():
            for stem in capped(stems, int(caps[kind] * share)):
                if stem in images:
                    detect._place(
                        images[stem], out, split, f"base_{stem}", texts[stem].splitlines()
                    )
                    counts[f"{split} {kind}"] += 1
    return counts


def remap_home(home: Path, out: Path, mapping: dict[int, int]) -> Counter[str]:
    """The home calibrate and test frames with student class numbers, for the comparison."""
    counts: Counter[str] = Counter()
    for split in ("calibrate", "test"):
        for image in sorted((home / "images" / split).iterdir()):
            label = home / "labels" / split / f"{image.stem}.txt"
            text = label.read_text(encoding="utf-8") if label.exists() else ""
            detect._place(
                image, out, split, image.stem, detect.remap_lines(text, mapping).splitlines()
            )
            counts[split] += 1
    return counts


def pseudo_label(
    weights: Path, out: Path, mapping: dict[int, int], index: dict[str, int]
) -> int:  # pragma: no cover
    """Runs home26 over the Roboflow train and val images and adds its sure boxes."""
    from ultralytics.models import YOLO

    model = YOLO(str(weights))
    keep = {src: dst for src, dst in mapping.items() if dst not in {index[k] for k in PSEUDO_SKIP}}
    added = 0
    for split in ("train", "val"):
        images = sorted(
            p for p in (out / "images" / split).iterdir() if not p.stem.startswith("base_")
        )
        for start in range(0, len(images), 64):
            chunk = images[start : start + 64]
            results = model.predict(
                [str(p) for p in chunk], imgsz=320, conf=PSEUDO_SCORE, verbose=False
            )
            for image, result in zip(chunk, results, strict=True):
                added += _merge(
                    out / "labels" / split / f"{image.stem}.txt",
                    getattr(result, "boxes", None),
                    keep,
                )
    return added


def _merge(label: Path, found: Any, keep: dict[int, int]) -> int:  # noqa: ANN401  # pragma: no cover
    """Adds one image's home26 boxes to its label file. Returns how many were added."""
    if found is None:
        return 0
    rows = [
        (keep[int(c)], float(s), (float(b[0]), float(b[1]), float(b[2]), float(b[3])))
        for c, s, b in zip(found.cls, found.conf, found.xyxyn, strict=True)
        if int(c) in keep
    ]
    if not rows:
        return 0
    lines = label.read_text(encoding="utf-8").splitlines()
    more = add_pseudo(lines, rows)
    if len(more) > len(lines):
        label.write_text("\n".join(more) + "\n", encoding="utf-8")
    return len(more) - len(lines)
