"""The home set: labelled frames from our own clips, for the Around me detector. D-075.

Frames, boxes and splits live in frames/ under the home dataset folder. `build` writes them as
a YOLO set with our 98 classes, `mix` joins repeated home train frames with a sample of the
public set, and `score` measures a model the way the app runs it.

A label that is not one of our classes, such as surface, never reaches the YOLO files. The
model can not name those things, so scoring must not count them as misses.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roshni_train.detect import DetectClass, yolo_line

SPLITS = ("train", "calibrate", "test")
SQUASH = "squash"  # the frame stretched to a square, what the app does today
PAD = "pad"  # the frame kept in shape on a grey square, what Ultralytics trains on
PAD_GREY = 114
HIT_OVERLAP = 0.5
MOST_AREA = 0.85  # the app ignores a box this big, it is the room behind the item

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Truth:
    cls: int
    box: Box


@dataclass(frozen=True)
class Found:
    cls: int
    score: float
    box: Box


@dataclass
class Tally:
    hits: int = 0
    missed: int = 0
    extra: int = 0

    @property
    def recall(self) -> float:
        total = self.hits + self.missed
        return self.hits / total if total else 0.0

    @property
    def precision(self) -> float:
        total = self.hits + self.extra
        return self.hits / total if total else 0.0


def read_splits(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["file"]: r["split"] for r in csv.DictReader(f)}


def frame_lines(entry: dict[str, Any], index: dict[str, int]) -> tuple[list[str], Counter[str]]:
    """YOLO rows for one labels.json entry, and how many boxes of each unknown label were left."""
    lines: list[str] = []
    left: Counter[str] = Counter()
    w, h = entry["w"], entry["h"]
    for label, x0, y0, x1, y1 in entry["boxes"]:
        if label not in index:
            left[label] += 1
            continue
        line = yolo_line(index[label], x0 / w, y0 / h, x1 / w, y1 / h)
        if line:
            lines.append(line)
    return lines, left


def write_yaml(path: Path, root: Path, train: str, val: str, names: list[str]) -> None:
    rows = "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(names))
    text = f"path: {root.resolve().as_posix()}\ntrain: {train}\nval: {val}\nnames:\n{rows}"
    path.write_text(text, encoding="utf-8")


def build(frames: Path, classes: list[DetectClass], out: Path) -> dict[str, int]:
    """Writes the YOLO set. Images are cropped copies, so the sampled frames stay as they are."""
    from PIL import Image

    labels = json.loads((frames / "labels.json").read_text(encoding="utf-8"))
    splits = read_splits(frames / "splits.csv")
    index = {c.label: i for i, c in enumerate(classes)}
    placed: Counter[str] = Counter()
    left: Counter[str] = Counter()
    for name, split in sorted(splits.items()):
        entry = labels[name]
        images, rows = out / "images" / split, out / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        rows.mkdir(parents=True, exist_ok=True)
        with Image.open(frames / name[:19] / name) as im:
            im.convert("RGB").crop((0, 0, entry["w"], entry["h"])).save(images / name, quality=95)
        lines, skipped = frame_lines(entry, index)
        left.update(skipped)
        (rows / f"{Path(name).stem}.txt").write_text(
            "".join(f"{line}\n" for line in lines), encoding="utf-8"
        )
        placed[split] += 1
    write_yaml(out / "data.yaml", out, "images/train", "images/test", [c.label for c in classes])
    print("left out of the YOLO files:", dict(left))
    return dict(placed)


def stable_order(names: Iterable[str], seed: int) -> list[str]:
    """Names in an order that only depends on the name and the seed."""
    return sorted(names, key=lambda n: hashlib.sha256(f"{seed}{n}".encode()).hexdigest())


def choose_public(
    classes_of: dict[str, set[int]], count: int, per_class: int, seed: int
) -> list[str]:
    """A public sample. Every class gets up to `per_class` images, rarest class first, so
    nothing is forgotten, then the rest is filled at random."""
    by_class: dict[int, list[str]] = defaultdict(list)
    for name in stable_order(classes_of, seed):
        for cls in classes_of[name]:
            by_class[cls].append(name)
    chosen: dict[str, None] = {}
    for cls in sorted(by_class, key=lambda c: len(by_class[c])):
        have = sum(1 for n in chosen if cls in classes_of[n])
        for name in by_class[cls]:
            if have >= per_class or len(chosen) >= count:
                break
            if name not in chosen:
                chosen[name] = None
                have += 1
    for name in stable_order(classes_of, seed):
        if len(chosen) >= count:
            break
        chosen.setdefault(name)
    return list(chosen)


def _link(source: Path, target: Path) -> None:
    if not target.exists():
        os.link(source, target)


def mix(
    home: Path,
    public: Path,
    out: Path,
    repeats: int,
    count: int,
    per_class: int,
    seed: int = 0,
    names: Path | None = None,
) -> dict[str, int]:
    """Hard links only, so the mix costs no space. Validation stays the public val set,
    so the best epoch is picked without looking at any home frame. Class names come from
    `names` (a data.yaml) when given, else from the home set, D-098."""
    images, rows = out / "images" / "train", out / "labels" / "train"
    images.mkdir(parents=True, exist_ok=True)
    rows.mkdir(parents=True, exist_ok=True)
    classes_of: dict[str, set[int]] = {}
    for label in (public / "labels" / "train").glob("*.txt"):
        text = label.read_text(encoding="utf-8")
        classes_of[label.stem] = {int(line.split()[0]) for line in text.splitlines() if line}
    chosen = choose_public(classes_of, count, per_class, seed)
    files = {p.stem: p for p in (public / "images" / "train").iterdir()}
    for stem in chosen:
        _link(files[stem], images / files[stem].name)
        _link(public / "labels" / "train" / f"{stem}.txt", rows / f"{stem}.txt")
    shown = 0
    for image in sorted((home / "images" / "train").iterdir()):
        for r in range(repeats):
            _link(image, images / f"home{r:02d}_{image.name}")
            label = home / "labels" / "train" / f"{image.stem}.txt"
            _link(label, rows / f"home{r:02d}_{image.stem}.txt")
            shown += 1
    write_yaml(
        out / "data.yaml",
        out,
        "images/train",
        (public / "images" / "val").resolve().as_posix(),
        _names(names or home / "data.yaml"),
    )
    return {"public": len(chosen), "home": shown}


def _names(path: Path) -> list[str]:
    rows = path.read_text(encoding="utf-8").split("names:\n")[1].splitlines()
    return [json.loads(r.split(": ", 1)[1]) for r in rows]


def overlap(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    shared = w * h
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def area(box: Box) -> float:
    """The share of the frame a box covers, counting only the part inside the frame."""
    w = min(box[2], 1.0) - max(box[0], 0.0)
    h = min(box[3], 1.0) - max(box[1], 0.0)
    return max(w, 0.0) * max(h, 0.0)


def across_classes(found: list[Found], limit: float) -> list[Found]:
    """Keeps the stronger of two boxes of any class that cover the same thing."""
    kept: list[Found] = []
    for box in sorted(found, key=lambda f: -f.score):
        if all(overlap(box.box, k.box) <= limit for k in kept):
            kept.append(box)
    return kept


def tally(
    truth: list[Truth], found: list[Found], into: dict[int, Tally], need: float = HIT_OVERLAP
) -> None:
    """One frame. Each true box can be claimed once, by the strongest box of its class."""
    open_truth = list(truth)
    for box in sorted(found, key=lambda f: -f.score):
        best, best_overlap = None, need
        for t in open_truth:
            value = overlap(box.box, t.box)
            if t.cls == box.cls and value >= best_overlap:
                best, best_overlap = t, value
        if best is None:
            into.setdefault(box.cls, Tally()).extra += 1
        else:
            open_truth.remove(best)
            into.setdefault(box.cls, Tally()).hits += 1
    for t in open_truth:
        into.setdefault(t.cls, Tally()).missed += 1


def read_truth(path: Path) -> list[Truth]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cls, cx, cy, w, h = line.split()
        x, y, bw, bh = float(cx), float(cy), float(w), float(h)
        rows.append(Truth(int(cls), (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2)))
    return rows


def square(  # pragma: no cover
    image: Any,  # noqa: ANN401
    size: int,
    way: str,
) -> tuple[Any, float, float, float, float]:
    """The model's input, with the x scale, y scale, x shift and y shift that map a box
    on it back to fractions of the frame. BOX is the app's resize filter."""
    from PIL import Image

    w, h = image.size
    if way == SQUASH:
        return image.resize((size, size), Image.Resampling.BOX), 1.0, 1.0, 0.0, 0.0
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (PAD_GREY,) * 3)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    x_shift, y_shift = (side - w) / 2 / w, (side - h) / 2 / h
    return canvas.resize((size, size), Image.Resampling.BOX), side / w, side / h, x_shift, y_shift


def predict(
    weights: Path, images: list[Path], size: int, way: str, floor: float, nms: float
) -> dict[str, list[Found]]:  # pragma: no cover
    """Boxes per image stem, as fractions of the frame."""
    import numpy as np
    from PIL import Image
    from ultralytics.models import YOLO

    model = YOLO(str(weights))
    out: dict[str, list[Found]] = {}
    for path in images:
        with Image.open(path) as im:
            sq, sx, sy, dx, dy = square(im.convert("RGB"), size, way)
        bgr = np.asarray(sq)[:, :, ::-1].copy()
        found: Any = model.predict(bgr, imgsz=size, conf=floor, iou=nms, max_det=100, verbose=False)
        result = found[0]
        rows = []
        for box, score, cls in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
            strict=True,
        ):
            x0, y0, x1, y1 = (c / size for c in box)
            frame = (x0 * sx - dx, y0 * sy - dy, x1 * sx - dx, y1 * sy - dy)
            rows.append(Found(int(cls), score, frame))
        out[path.stem] = rows
    return out


def score(
    home: Path,
    split: str,
    found: dict[str, list[Found]],
    cut: float,
    cross: float | None = None,
    need: float = HIT_OVERLAP,
) -> dict[int, Tally]:
    """Tallies per class at one score cut. Classes never labelled in the frames are left out
    of `extra` by the caller, since an unlabelled class is not proof of a false box."""
    tallies: dict[int, Tally] = {}
    for stem, boxes in found.items():
        kept = [b for b in boxes if b.score >= cut and area(b.box) <= MOST_AREA]
        if cross is not None:
            kept = across_classes(kept, cross)
        tally(read_truth(home / "labels" / split / f"{stem}.txt"), kept, tallies, need)
    return tallies


def report(tallies: dict[int, Tally], names: list[str]) -> dict[str, Any]:
    """Totals over the classes the frames label, and every other class's count of boxes."""
    labelled = {c: t for c, t in tallies.items() if t.hits + t.missed}
    total = Tally(
        sum(t.hits for t in labelled.values()),
        sum(t.missed for t in labelled.values()),
        sum(t.extra for t in labelled.values()),
    )
    other = {names[c]: t.extra for c, t in tallies.items() if c not in labelled}
    return {
        "recall": round(total.recall, 3),
        "precision": round(total.precision, 3),
        "hits": total.hits,
        "missed": total.missed,
        "extra": total.extra,
        "per_class": {
            names[c]: f"{t.hits}/{t.hits + t.missed} extra {t.extra}"
            for c, t in sorted(labelled.items(), key=lambda kv: names[kv[0]])
        },
        "other_classes": dict(sorted(other.items(), key=lambda kv: -kv[1])),
    }
