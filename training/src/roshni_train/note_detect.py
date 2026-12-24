"""The note finder, one class YOLO11n that boxes each banknote in a photo. D-073.

The note classifier squashes the whole frame and gives one answer, so two notes match no
class it learned. The finder boxes each note first and the app gives each box to the same
classifier. Public photos almost all hold one note, so this module cuts notes out of them
and draws composite photos with several notes.

    seed    a first finder from the Roboflow boxes alone, used only to box pk_currency
    cut     each boxed note outlined by SAM and saved with its outline as a cutout
    build   the YOLO dataset, real single note photos, composites and empty scenes

Notes stay as they were photographed, folds included, because a folded note is a real
note and the classifier has seen them. A cutout must only be one solid shape that stays
off the frame edge.

The classifier never trained on a pk_currency test session, so test composites made from
those cutouts measure the whole chain fairly. Backgrounds are split by hash of their group,
so no photo crosses a split either.

The app squashes the upright frame to a square, so a scene is drawn at 4:3 or 3:4 and then
squashed the same way. Boxes follow the pixels that stay visible, because the visible part
is what the classifier receives.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from roshni_train.boxes import voc_boxes
from roshni_train.detect import yolo_line

SIDE = 640
CANVAS_LONG = 960
CANVAS_SHORT = 720
MIN_ASPECT = 1.0
MAX_ASPECT = 3.0
MIN_FILL = 0.8
MIN_AREA = 0.02
MAX_AREA = 0.85
EDGE = 3
MIN_VISIBLE = 0.25
RF_VALUES = ("10", "20", "50", "100", "500", "1000", "5000")
SPLITS = ("train", "val", "test")
LAYOUT_WEIGHTS = {"single": 2, "side": 4, "scatter": 3, "fan": 2, "overlap": 3, "pile": 1}
PLAIN_SHARE = 0.2
DISTRACTOR_SHARE = 0.35
SHADOW_SHARE = 0.7


@dataclass(frozen=True)
class Source:
    """One photo holding a note. `box` is left, top, right, bottom in pixels."""

    path: Path
    value: str
    split: str
    origin: str
    box: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class Spot:
    """Where one note goes, as fractions of the canvas, its long side and turn in degrees."""

    x: float
    y: float
    long: float
    angle: float


@dataclass(frozen=True)
class Placed:
    """One note in a finished scene. The box is corner fractions of the visible pixels."""

    index: int
    box: tuple[float, float, float, float]
    visible: float


def rf_value(label: str) -> str | None:
    """10Rupee and the like to 10. The stray class naming every value gives None."""
    value = label.removesuffix("Rupee")
    return value if value in RF_VALUES else None


def rf_source(stem: str) -> str:
    """A Roboflow file stem without its hash, so copies of one photo share a key."""
    return stem.split(".rf.")[0]


def hash_split(key: str, val_percent: int = 5, test_percent: int = 5) -> str:
    """A stable split by name, so rebuilding gives the same split."""
    bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    if bucket < test_percent:
        return "test"
    return "val" if bucket < test_percent + val_percent else "train"


def pk_sources(manifest: Path, root: Path) -> Iterator[Source]:
    with manifest.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["source"] == "pk_currency" and r["split"] in SPLITS:
                value = r["label"].split("_")[1]
                yield Source(root / r["path"], value, r["split"], "pk_currency")


def rf_sources(folder: Path) -> Iterator[Source]:
    """One boxed note per source photo. Photos with two boxes are left out of cutouts."""
    for name, split in (("train", "train"), ("valid", "val")):
        found: dict[Path, list[Any]] = defaultdict(list)
        for box in voc_boxes(folder / name):
            found[box.image].append(box)
        seen: set[str] = set()
        for image, boxes in sorted(found.items()):
            key = rf_source(image.stem)
            value = rf_value(boxes[0].label)
            if len(boxes) != 1 or value is None or key in seen:
                continue
            seen.add(key)
            b = boxes[0]
            yield Source(image, value, split, "rf", (b.left, b.top, b.right, b.bottom))


def background_rows(manifest: Path, root: Path) -> dict[str, list[Path]]:
    """Dollar Street room photos by split, split by group so one home stays together."""
    out: dict[str, list[Path]] = defaultdict(list)
    with manifest.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["source"] == "dollar_street":
                out[hash_split(r["group"])].append(root / r["path"])
    return dict(out)


def read_image(path: Path) -> np.ndarray | None:
    """cv2.imread fails on some Windows paths, so bytes are decoded instead."""
    try:
        data = np.fromfile(str(path), np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def read_cutout(path: Path) -> np.ndarray:
    note = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if note is None or note.ndim != 3 or note.shape[2] != 4:
        raise ValueError(f"{path} is not a cutout")
    return note


def write_image(path: Path, image: np.ndarray, quality: int = 92) -> None:
    suffix = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if suffix == ".jpg" else []
    ok, data = cv2.imencode(suffix, image, params)
    if not ok:
        raise ValueError(f"cannot encode {path}")
    data.tofile(str(path))


def largest_shape(mask: np.ndarray) -> np.ndarray | None:
    """The biggest outline in a 0 or 255 mask, or None when the mask is empty."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea) if contours else None


def shape_is_note(shape: np.ndarray, height: int, width: int) -> bool:
    """One solid note sized shape that stays off the frame edge. Folded notes pass."""
    area = cv2.contourArea(shape)
    if not MIN_AREA * height * width <= area <= MAX_AREA * height * width:
        return False
    _, (rw, rh), _ = cv2.minAreaRect(shape)
    if min(rw, rh) < 1:
        return False
    if not MIN_ASPECT <= max(rw, rh) / min(rw, rh) <= MAX_ASPECT or area / (rw * rh) < MIN_FILL:
        return False
    x, y, w, h = cv2.boundingRect(shape)
    return x >= EDGE and y >= EDGE and x + w <= width - EDGE and y + h <= height - EDGE


def cut_from_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """The note as BGRA, turned so its long side is level, or None when the shape fails."""
    solid = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    shape = largest_shape(solid)
    h, w = image.shape[:2]
    if shape is None or not shape_is_note(shape, h, w):
        return None
    alpha: np.ndarray = np.zeros((h, w), np.uint8)
    cv2.drawContours(alpha, [shape], -1, 255, cv2.FILLED)
    alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8))
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(shape)
    if rw < rh:
        angle += 90
        rw, rh = rh, rw
    turn = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    pad = 4
    out_w, out_h = math.ceil(rw) + 2 * pad, math.ceil(rh) + 2 * pad
    turn[0, 2] += out_w / 2 - cx
    turn[1, 2] += out_h / 2 - cy
    note = np.dstack([image, alpha])
    return cv2.warpAffine(note, turn, (out_w, out_h), flags=cv2.INTER_AREA)


def spots(layout: str, count: int, rng: random.Random) -> list[Spot]:
    """Where `count` notes go for one layout. Fractions may leave the frame a little."""
    if layout == "single":
        return [
            Spot(
                rng.uniform(0.3, 0.7),
                rng.uniform(0.3, 0.7),
                rng.uniform(0.35, 0.9),
                rng.uniform(0, 360),
            )
        ]
    long = rng.uniform(0.3, 0.6) if count <= 3 else rng.uniform(0.25, 0.42)
    base = rng.uniform(0, 360)
    if layout == "side":
        return _side(count, long, base, rng)
    if layout == "fan":
        return _fan(count, long, base, rng)
    if layout == "overlap":
        return _overlap(count, long, base, rng)
    spread = 0.14 if layout == "pile" else 0.32
    return [
        Spot(
            0.5 + rng.uniform(-spread, spread),
            0.5 + rng.uniform(-spread, spread),
            long * rng.uniform(0.9, 1.1),
            rng.uniform(0, 360),
        )
        for _ in range(count)
    ]


def _side(count: int, long: float, base: float, rng: random.Random) -> list[Spot]:
    """Notes laid next to each other along their short side, or end to end."""
    step = long * rng.uniform(0.55, 0.75) if rng.random() < 0.6 else long * rng.uniform(1.0, 1.15)
    across = math.radians(base + 90 if step < long else base)
    start = -(count - 1) / 2
    return [
        Spot(
            0.5 + (start + i) * step * math.cos(across) + rng.uniform(-0.02, 0.02),
            0.5 + (start + i) * step * math.sin(across) + rng.uniform(-0.02, 0.02),
            long * rng.uniform(0.95, 1.05),
            base + rng.uniform(-8, 8),
        )
        for i in range(count)
    ]


def _fan(count: int, long: float, base: float, rng: random.Random) -> list[Spot]:
    """Notes held at one end and opened like playing cards."""
    step = rng.uniform(12, 30)
    start = base - step * (count - 1) / 2
    px, py = 0.5 + rng.uniform(-0.05, 0.05), 0.5 + rng.uniform(-0.05, 0.05)
    out = []
    for i in range(count):
        angle = start + i * step
        reach = long * 0.35
        out.append(
            Spot(
                px + reach * math.cos(math.radians(angle)),
                py + reach * math.sin(math.radians(angle)),
                long,
                angle,
            )
        )
    return out


def _overlap(count: int, long: float, base: float, rng: random.Random) -> list[Spot]:
    """A short stack, each note slid along so part of the one below shows."""
    slide = long * rng.uniform(0.3, 0.7)
    turn = math.radians(base + rng.uniform(-20, 20))
    start = -(count - 1) / 2
    return [
        Spot(
            0.5 + (start + i) * slide * math.cos(turn),
            0.5 + (start + i) * slide * math.sin(turn),
            long,
            base + rng.uniform(-12, 12),
        )
        for i in range(count)
    ]


def turned(note: np.ndarray, long_px: float, angle: float, rng: random.Random) -> np.ndarray:
    """The note sized, turned and given a little camera tilt, on a tight BGRA canvas."""
    h, w = note.shape[:2]
    scale = long_px / max(h, w)
    size = math.ceil(math.hypot(w, h) * scale) + 8
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    turn[0, 2] += size / 2 - w / 2
    turn[1, 2] += size / 2 - h / 2
    flat = cv2.warpAffine(note, turn, (size, size), flags=cv2.INTER_AREA)
    tilt = size * 0.05
    corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    moved = corners + np.array(
        [[rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt)] for _ in range(4)], np.float32
    )
    warp = cv2.getPerspectiveTransform(corners, moved)
    return cv2.warpPerspective(flat, warp, (size, size), flags=cv2.INTER_LINEAR)


def _window(
    canvas_shape: tuple[int, ...], left: int, top: int, size: int
) -> tuple[slice, slice, slice, slice] | None:
    """Matching slices of the canvas and a pasted square, None when they do not meet."""
    height, width = canvas_shape[:2]
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(left + size, width), min(top + size, height)
    if x0 >= x1 or y0 >= y1:
        return None
    return slice(y0, y1), slice(x0, x1), slice(y0 - top, y1 - top), slice(x0 - left, x1 - left)


def paste(
    canvas: np.ndarray,
    owner: np.ndarray,
    piece: np.ndarray,
    x: float,
    y: float,
    index: int,
    rng: random.Random,
) -> None:
    """Draws a piece centred on x, y pixels with a soft shadow and marks who owns each pixel.

    `index` below zero draws an object that is not a note, and it still hides notes under it.
    """
    size = piece.shape[0]
    left, top = round(x - size / 2), round(y - size / 2)
    window = _window(canvas.shape, left, top, size)
    if window is None:
        return
    cy, cx, py, px = window
    alpha = piece[py, px, 3].astype(np.float32) / 255
    if rng.random() < SHADOW_SHARE:
        reach = max(2, size // 60)
        dx, dy = rng.randint(-reach, reach), rng.randint(0, reach)
        blurred = cv2.GaussianBlur(piece[:, :, 3], (0, 0), max(1.0, reach / 1.5))
        moved = np.roll(np.roll(blurred, dy, axis=0), dx, axis=1)
        shade = 1 - rng.uniform(0.2, 0.45) * moved[py, px].astype(np.float32) / 255
        canvas[cy, cx] = canvas[cy, cx] * shade[:, :, None]
    gain = rng.uniform(0.85, 1.12)
    colour = np.clip(piece[py, px, :3].astype(np.float32) * gain, 0, 255)
    canvas[cy, cx] = canvas[cy, cx] * (1 - alpha[:, :, None]) + colour * alpha[:, :, None]
    owner[cy, cx][alpha > 0.5] = index


def resolve(owner: np.ndarray, areas: dict[int, int]) -> list[Placed]:
    """Each note's visible box. A note with too little showing is left out of the labels."""
    height, width = owner.shape
    placed = []
    for index, area in sorted(areas.items()):
        ys, xs = np.nonzero(owner == index)
        visible = len(xs) / area if area else 0.0
        if visible < MIN_VISIBLE:
            continue
        box = (
            float(xs.min()) / width,
            float(ys.min()) / height,
            (float(xs.max()) + 1) / width,
            (float(ys.max()) + 1) / height,
        )
        placed.append(Placed(index, box, min(visible, 1.0)))
    return placed


def backdrop(photo: np.ndarray | None, width: int, height: int, rng: random.Random) -> np.ndarray:
    """A close part of a room photo, as a table or bed fills a photo of notes, or a plain sheet."""
    if photo is None or rng.random() < PLAIN_SHARE:
        colour = np.array([rng.randint(30, 235) for _ in range(3)], np.float32)
        ramp = np.linspace(rng.uniform(0.75, 1), rng.uniform(0.75, 1), width, dtype=np.float32)
        sheet = colour[None, None, :] * ramp[None, :, None]
        return np.repeat(sheet, height, axis=0)
    ph, pw = photo.shape[:2]
    share = rng.uniform(0.25, 1.0)
    cw = max(32, int(min(pw, ph * width / height) * share))
    ch = max(32, int(cw * height / width))
    x, y = rng.randint(0, max(0, pw - cw)), rng.randint(0, max(0, ph - ch))
    part = photo[y : y + ch, x : x + cw]
    return cv2.resize(part, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def paper(rng: random.Random, size: int) -> np.ndarray:
    """A BGRA sheet with lines of dark marks, like a receipt, a card or a printed page."""
    width = rng.randint(size // 3, size)
    height = int(width * rng.uniform(0.5, 1.6))
    shade = rng.randint(190, 255)
    sheet = np.full((height, width, 3), shade, np.uint8)
    tint = [rng.randint(-25, 10) for _ in range(3)]
    sheet = np.clip(sheet.astype(np.int16) + np.array(tint, np.int16), 0, 255).astype(np.uint8)
    line = max(6, height // 14)
    for y in range(line, height - line, line):
        end = rng.randint(width // 3, width - 4)
        cv2.line(sheet, (4, y), (end, y), (40, 40, 40), max(1, line // 4))
    return np.dstack([sheet, np.full((height, width), 255, np.uint8)])


def patch(photo: np.ndarray, rng: random.Random, size: int) -> np.ndarray:
    """A sharp edged rectangle of some other photo, standing in for a box or a packet."""
    w = rng.randint(size // 3, size)
    h = int(w * rng.uniform(0.45, 1.2))
    part = cv2.resize(backdrop(photo, w, h, rng), (w, h)).astype(np.uint8)
    return np.dstack([part, np.full((h, w), 255, np.uint8)])


def finish(scene: np.ndarray, rng: random.Random) -> np.ndarray:
    """Light, colour, focus and noise for the whole photo, then the app's square squash."""
    out = scene * np.array([rng.uniform(0.88, 1.12) for _ in range(3)], np.float32)
    out = 255 * np.clip(out / 255, 0, 1) ** rng.uniform(0.7, 1.4)
    out = out * rng.uniform(0.7, 1.15)
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.6, 1.8))
    if rng.random() < 0.4:
        seed = rng.randint(0, 2**31 - 1)
        out = out + np.random.default_rng(seed).normal(0, rng.uniform(2, 8), out.shape)
    square = cv2.resize(np.clip(out, 0, 255), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return square.astype(np.uint8)


def scene(
    notes: list[np.ndarray],
    layout: str,
    photos: list[np.ndarray | None],
    rng: random.Random,
) -> tuple[np.ndarray, list[Placed]]:
    """One composite photo, squashed to the model's square, and its visible notes.

    `photos` gives the background first, and more photos for distractors. An empty `notes`
    makes an empty scene. Fractions in boxes survive the squash unchanged.
    """
    wide = rng.random() < 0.3
    width, height = (CANVAS_LONG, CANVAS_SHORT) if wide else (CANVAS_SHORT, CANVAS_LONG)
    canvas = backdrop(photos[0], width, height, rng)
    owner = np.full((height, width), -1, np.int16)
    longest = max(width, height)
    if rng.random() < DISTRACTOR_SHARE or not notes:
        for _ in range(rng.randint(1, 2)):
            source = photos[-1]
            if source is not None and rng.random() < 0.5:
                piece = patch(source, rng, longest // 2)
            else:
                piece = paper(rng, longest // 2)
            piece = turned(piece, max(piece.shape[:2]), rng.uniform(0, 360), rng)
            paste(
                canvas,
                owner,
                piece,
                rng.uniform(0, width),
                rng.uniform(0, height),
                -2,
                rng,
            )
    areas: dict[int, int] = {}
    where = spots(layout, len(notes), rng) if notes else []
    for i, (note, spot) in enumerate(zip(notes, where, strict=True)):
        piece = turned(note, spot.long * longest, spot.angle, rng)
        areas[i] = int((piece[:, :, 3] > 127).sum())
        paste(canvas, owner, piece, spot.x * width, spot.y * height, i, rng)
    return finish(canvas, rng), resolve(owner, areas)


def pick_notes(
    notes: tuple[tuple[str, str], ...], count: int, rng: random.Random
) -> list[tuple[str, str]]:
    """Up to `count` different notes, each value equally likely, because cutouts are uneven."""
    by_value: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for note in notes:
        by_value[note[1]].append(note)
    chosen: list[tuple[str, str]] = []
    while len(chosen) < count and by_value:
        value = rng.choice(sorted(by_value))
        group = by_value[value]
        chosen.append(group.pop(rng.randrange(len(group))))
        if not group:
            del by_value[value]
    return chosen


def for_gate(cutouts: list[dict[str, Any]], rf_train: set[str]) -> list[dict[str, Any]]:
    """Roboflow's val notes move to test, as the classifier never trained on Roboflow.

    pk_currency alone leaves too few high notes, as most of those photos run off the frame.
    A photo with a copy in Roboflow's train folder is dropped, so no source crosses.
    """
    out = []
    for c in cutouts:
        moved = c["origin"] == "rf" and c["split"] == "val"
        if moved and rf_source(Path(c["photo"]).stem) in rf_train:
            continue
        out.append({**c, "split": "test"} if moved else c)
    return out


def choose_layout(rng: random.Random) -> tuple[str, int]:
    """A layout and how many notes it holds."""
    names, weights = zip(*LAYOUT_WEIGHTS.items(), strict=True)
    layout = rng.choices(names, weights)[0]
    if layout == "single":
        return layout, 1
    if layout == "pile":
        return layout, rng.randint(3, 5)
    if layout in ("overlap", "fan"):
        return layout, rng.randint(2, 4)
    return layout, rng.choices((2, 3, 4, 5), (5, 3, 1, 1))[0]


def label_lines(placed: list[Placed]) -> list[str]:
    lines = (yolo_line(0, *p.box) for p in placed)
    return [line for line in lines if line is not None]


def write_sample(out: Path, split: str, name: str, image: np.ndarray, lines: list[str]) -> None:
    images, labels = out / "images" / split, out / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    write_image(images / f"{name}.jpg", image)
    (labels / f"{name}.txt").write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")


def write_yaml(out: Path) -> Path:
    path = out / "data.yaml"
    text = (
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        'names:\n  0: "note"\n'
    )
    path.write_text(text, encoding="utf-8")
    return path


def build_seed(folder: Path, out: Path) -> dict[str, int]:
    """The Roboflow photos as a YOLO dataset. Every box is a note, whatever its class."""
    counts: dict[str, int] = defaultdict(int)
    for name, split in (("train", "train"), ("valid", "val")):
        found: dict[Path, list[Any]] = defaultdict(list)
        for box in voc_boxes(folder / name):
            found[box.image].append(box)
        for image, boxes in sorted(found.items()):
            photo = read_image(image)
            if photo is None:
                continue
            h, w = photo.shape[:2]
            rows = (yolo_line(0, b.left / w, b.top / h, b.right / w, b.bottom / h) for b in boxes)
            write_sample(out, split, image.stem, photo, [r for r in rows if r is not None])
            counts[split] += 1
    write_yaml(out)
    return dict(counts)


def find_boxes(
    sources: list[Source], weights: Path
) -> dict[Path, tuple[float, float, float, float]]:  # pragma: no cover
    """Boxes for photos that have none, from the seed finder, best box of each photo."""
    from ultralytics.models import YOLO

    model: Any = YOLO(str(weights))
    found: dict[Path, tuple[float, float, float, float]] = {}
    for source in sources:
        result = model.predict(str(source.path), imgsz=SIDE, conf=0.4, verbose=False)[0]
        if result.boxes is not None and len(result.boxes) > 0:
            best = int(result.boxes.conf.argmax())
            x0, y0, x1, y1 = (float(v) for v in result.boxes.xyxy[best])
            found[source.path] = (x0, y0, x1, y1)
    return found


def cut_all(
    sources: list[Source], out: Path, sam_weights: str = "sam2.1_t.pt"
) -> list[dict[str, Any]]:  # pragma: no cover
    """Outlines each boxed note with SAM and saves those that pass as `<split>/<n>.png`."""
    from ultralytics.models import SAM

    model = SAM(sam_weights)
    records: list[dict[str, Any]] = []
    for n, source in enumerate(sources):
        image = read_image(source.path)
        if image is None or source.box is None:
            continue
        result = model.predict(image, bboxes=[list(source.box)], verbose=False)[0]
        if result.masks is None or len(result.masks.data) == 0:
            continue
        mask = result.masks.data[0].cpu().numpy().astype(np.uint8) * 255
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        note = cut_from_mask(image, mask)
        if note is None:
            continue
        folder = out / source.split
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{source.origin}_{source.value}_{n:05d}.png"
        write_image(target, note)
        records.append(
            {
                "path": target.as_posix(),
                "value": source.value,
                "split": source.split,
                "origin": source.origin,
                "photo": source.path.as_posix(),
                "box": list(source.box),
            }
        )
    (out / "cutouts.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    return records


@dataclass(frozen=True)
class Batch:
    """A slice of one split's composites, sized to run in one worker process."""

    split: str
    first: int
    count: int
    seed: int
    notes: tuple[tuple[str, str], ...]
    photos: tuple[str, ...]
    out: str
    empty_share: float = 0.1


def draw_batch(batch: Batch) -> list[dict[str, Any]]:
    """Draws one batch of scenes and returns what each one holds, for the gate."""
    rng = random.Random(f"{batch.seed}:{batch.split}:{batch.first}")
    out = Path(batch.out)
    records: list[dict[str, Any]] = []
    for n in range(batch.first, batch.first + batch.count):
        empty = rng.random() < batch.empty_share
        layout, count = choose_layout(rng)
        chosen = [] if empty else pick_notes(batch.notes, count, rng)
        notes = [read_cutout(Path(path)) for path, _ in chosen]
        photos = [read_image(Path(rng.choice(batch.photos))) for _ in range(2)]
        image, placed = scene(notes, layout, photos, rng)
        name = f"scene_{batch.split}_{n:06d}"
        write_sample(out, batch.split, name, image, label_lines(placed))
        records.append(
            {
                "file": f"images/{batch.split}/{name}.jpg",
                "layout": "empty" if empty else layout,
                "notes": [
                    {"value": chosen[p.index][1], "box": list(p.box), "visible": p.visible}
                    for p in placed
                ],
                "hidden": len(notes) - len(placed),
            }
        )
    return records


def batches(
    split: str,
    total: int,
    cutouts: list[dict[str, Any]],
    photos: list[Path],
    out: Path,
    seed: int = 0,
    size: int = 200,
) -> list[Batch]:
    notes = tuple((str(c["path"]), str(c["value"])) for c in cutouts if c["split"] == split)
    names = tuple(str(p) for p in photos)
    return [
        Batch(split, first, min(size, total - first), seed, notes, names, str(out))
        for first in range(0, total, size)
    ]


def cut_stage(
    manifest: Path, root: Path, rf_folder: Path, seed: Path, out: Path
) -> list[dict[str, Any]]:  # pragma: no cover
    """Boxes pk_currency with the seed finder, keeps those boxes, then cuts both sets."""
    out.mkdir(parents=True, exist_ok=True)
    pk = list(pk_sources(manifest, root))
    boxes = find_boxes(pk, seed)
    rows = [
        {"path": s.path.as_posix(), "split": s.split, "box": list(boxes[s.path])}
        for s in pk
        if s.path in boxes
    ]
    (out / "pk_boxes.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    boxed = [replace(s, box=boxes[s.path]) for s in pk if s.path in boxes]
    return cut_all(boxed + list(rf_sources(rf_folder)), out)


def squash(image: np.ndarray) -> np.ndarray:
    """The app's square squash of a whole photo."""
    return cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def add_real_singles(
    boxes_file: Path, manifest: Path, root: Path, out: Path
) -> list[dict[str, Any]]:
    """pk_currency photos with their seed boxes. Test rows also go to the gate's records."""
    values = {s.path.as_posix(): s.value for s in pk_sources(manifest, root)}
    records: list[dict[str, Any]] = []
    for n, row in enumerate(json.loads(boxes_file.read_text(encoding="utf-8"))):
        photo = read_image(Path(row["path"]))
        if photo is None:
            continue
        h, w = photo.shape[:2]
        x0, y0, x1, y1 = row["box"]
        box = [x0 / w, y0 / h, x1 / w, y1 / h]
        name = f"pk_{n:05d}"
        line = yolo_line(0, *box)
        write_sample(out, row["split"], name, squash(photo), [line] if line else [])
        if row["split"] == "test":
            note = {"value": values[row["path"]], "box": box, "visible": 1.0}
            records.append(
                {
                    "file": f"images/test/{name}.jpg",
                    "layout": "real_single",
                    "notes": [note],
                    "hidden": 0,
                }
            )
    return records


def add_negatives(paths: list[Path], out: Path, split: str, prefix: str) -> int:
    """Whole photos with no note, written with an empty label file."""
    written = 0
    for path in paths:
        photo = read_image(path)
        if photo is not None:
            write_sample(out, split, f"{prefix}_{written:05d}", squash(photo), [])
            written += 1
    return written


def other_rows(manifest: Path, root: Path) -> dict[str, list[Path]]:
    """pk_currency's unknown photos by split. Many are blank paper cut to a note's shape."""
    out: dict[str, list[Path]] = defaultdict(list)
    with manifest.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["source"] == "pk_currency" and r["label"] == "unknown":
                out[hash_split(r["path"])].append(root / r["path"])
    return dict(out)


def build(
    cutouts: Path,
    manifest: Path,
    root: Path,
    rf_folder: Path,
    out: Path,
    sizes: dict[str, int],
    seed: int = 0,
    workers: int = 6,
) -> dict[str, int]:  # pragma: no cover
    """The whole dataset. `scenes.json` beside it lists what the gate must score."""
    counts = build_seed(rf_folder, out)
    records = add_real_singles(cutouts / "pk_boxes.json", manifest, root, out)
    rooms = background_rows(manifest, root)
    others = other_rows(manifest, root)
    rng = random.Random(seed)
    for split, share in (("train", 0.0625), ("val", 0.1)):
        chosen = rng.sample(rooms[split], int(len(rooms[split]) * share))
        counts[f"{split}_rooms"] = add_negatives(chosen, out, split, "room")
        counts[f"{split}_others"] = add_negatives(others.get(split, []), out, split, "other")
    rf_train = {rf_source(p.stem) for p in (rf_folder / "train").glob("*.jpg")}
    cuts = for_gate(json.loads((cutouts / "cutouts.json").read_text(encoding="utf-8")), rf_train)
    jobs = [
        job
        for split, total in sizes.items()
        for job in batches(split, total, cuts, rooms[split], out, seed)
    ]
    with ProcessPoolExecutor(workers) as pool:
        for batch, drawn in zip(jobs, pool.map(draw_batch, jobs), strict=True):
            counts[f"{batch.split}_scenes"] = counts.get(f"{batch.split}_scenes", 0) + len(drawn)
            if batch.split == "test":
                records.extend(drawn)
    (out / "scenes.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    write_yaml(out)
    return counts


def fresh(
    cutouts: Path,
    manifest: Path,
    root: Path,
    rf_folder: Path,
    out: Path,
    total: int,
    seed: int,
    workers: int = 6,
) -> int:  # pragma: no cover
    """New test scenes for rules tuned on the old ones. Same held out notes, new scenes."""
    rf_train = {rf_source(p.stem) for p in (rf_folder / "train").glob("*.jpg")}
    cuts = for_gate(json.loads((cutouts / "cutouts.json").read_text(encoding="utf-8")), rf_train)
    jobs = batches("test", total, cuts, background_rows(manifest, root)["test"], out, seed)
    with ProcessPoolExecutor(workers) as pool:
        records = [record for drawn in pool.map(draw_batch, jobs) for record in drawn]
    (out / "scenes.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    return len(records)


def note_json(file: str, digest: str, input_size: int) -> dict[str, Any]:
    """The app's metadata for the finder. `min_score` and `nms_overlap` come from the gate."""
    return {
        "file": file,
        "model_digest": digest,
        "model": "YOLO11n, Ultralytics, one class, trained on Roboflow PKR photos, pk_currency "
        "and composite scenes, D-073. TFLite float32, NMS in the app.",
        "format": "yolo",
        "accelerator": "cpu",
        "input_size": input_size,
        "outputs": ["one row per candidate, left top right bottom fractions, score, class"],
        "min_score": 0.6,
        "high_score": 0.75,
        "nms_overlap": 0.7,
        "labels": ["note"],
        "names": {"note": {"urdu": "نوٹ", "transliteration": "note"}},
    }
