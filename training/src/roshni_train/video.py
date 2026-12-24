"""Plain phone video to still frames, for box labels and OCR replay. D-075.

`frames.py` makes classifier rows from clips whose name is the label. A walk through a
home has no single label, so this module only cuts stills. It keeps full resolution,
because small print needs it, and it leaves the labels to a later step.

Blur is judged against the clip's own median sharpness, since a plain wall and a shelf
of packs differ more than a sharp frame and a blurred one. A frame that looks like the
last kept frame adds nothing and is dropped too.

Every sampled frame gets a row in frames.csv, kept or not, with the second it came from.
Time blocks are cut from that column, so neighbouring frames never cross a split.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from roshni_train.grouping import dhash

RATE = 2.0
BLUR_SHARE = 0.4
MAX_DISTANCE = 10
JPEG_QUALITY = 92
SHEET_COLUMNS = 8
SHEET_THUMB = 240
KEPT = "kept"
BLURRED = "blurred"
DUPLICATE = "duplicate"
GAP_SECONDS = 1.0
TRAIN = "train"
CALIBRATE = "calibrate"
TEST = "test"


@dataclass(frozen=True)
class Sampled:
    clip: str
    index: int
    second: float
    sharpness: float
    status: str

    @property
    def name(self) -> str:
        return f"{self.clip}_{self.index:04d}.jpg"


def sharpness(grey: np.ndarray) -> float:
    """Variance of the Laplacian. Higher means sharper."""
    import cv2

    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def read_marks(clip: Path, rate: float = RATE) -> Iterator[tuple[float, np.ndarray]]:
    """(second, BGR frame) at each 1/rate second mark. Rotation follows the clip."""
    import cv2

    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise ValueError(f"{clip.name}: cannot be decoded")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    index = 0
    next_mark = 0.0
    try:
        while capture.grab():
            second = index / fps
            if second >= next_mark:
                ok, bgr = capture.retrieve()
                if ok:
                    yield second, bgr
                next_mark += 1.0 / rate
            index += 1
    finally:
        capture.release()


def choose(
    scores: list[float], hashes: list[np.ndarray], blur_share: float, max_distance: int
) -> list[str]:
    """One status per frame. Blur goes first, so a blurred frame never blocks a sharp twin."""
    floor = float(np.median(scores)) * blur_share if scores else 0.0
    status: list[str] = []
    last: np.ndarray | None = None
    for score, bits in zip(scores, hashes, strict=True):
        if score < floor:
            status.append(BLURRED)
        elif last is not None and int(np.count_nonzero(bits != last)) <= max_distance:
            status.append(DUPLICATE)
        else:
            status.append(KEPT)
            last = bits
    return status


def sample(
    clip: Path,
    out: Path,
    rate: float = RATE,
    blur_share: float = BLUR_SHARE,
    max_distance: int = MAX_DISTANCE,
) -> list[Sampled]:
    """Write the kept frames of one clip under out/<clip stem>/ and return every row.

    Two passes over the clip keep memory flat, a 4 minute clip is too big to hold.
    """
    import cv2

    seconds: list[float] = []
    scores: list[float] = []
    hashes: list[np.ndarray] = []
    for second, bgr in read_marks(clip, rate):
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        seconds.append(second)
        scores.append(sharpness(grey))
        hashes.append(dhash(Image.fromarray(grey)))
    status = choose(scores, hashes, blur_share, max_distance)
    rows = [
        Sampled(clip.stem, i, round(seconds[i], 3), round(scores[i], 1), status[i])
        for i in range(len(seconds))
    ]
    folder = out / clip.stem
    folder.mkdir(parents=True, exist_ok=True)
    for row, (_, bgr) in zip(rows, read_marks(clip, rate), strict=True):
        if row.status == KEPT:
            cv2.imwrite(str(folder / row.name), bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return rows


def write_rows(rows: list[Sampled], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "index", "second", "sharpness", "status", "file"])
        for r in rows:
            writer.writerow([r.clip, r.index, r.second, r.sharpness, r.status, r.name])


def contact_sheet(
    images: list[Path], path: Path, columns: int = SHEET_COLUMNS, thumb: int = SHEET_THUMB
) -> None:
    """A grid of small frames, each marked with its file number, for looking through a clip."""
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb, rows * thumb), "black")
    draw = ImageDraw.Draw(sheet)
    for i, image in enumerate(images):
        with Image.open(image) as source:
            small = source.convert("RGB")
            small.thumbnail((thumb, thumb))
        x, y = (i % columns) * thumb, (i // columns) * thumb
        sheet.paste(small, (x, y))
        draw.rectangle((x, y, x + 44, y + 14), fill="black")
        draw.text((x + 2, y + 1), image.stem[-4:], fill="yellow")
    sheet.save(path, quality=85)


def read_rows(path: Path) -> list[Sampled]:
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Sampled(
                r["clip"], int(r["index"]), float(r["second"]), float(r["sharpness"]), r["status"]
            )
            for r in csv.DictReader(f)
        ]


def time_blocks(
    rows: list[Sampled],
    excluded: set[str],
    blocks: tuple[tuple[str, float], ...] = ((TRAIN, 0.6), (CALIBRATE, 0.2), (TEST, 0.2)),
    gap: float = GAP_SECONDS,
) -> dict[str, str]:
    """File name to train, calibrate or test. D-036, D-046, D-044.

    Each clip is cut into runs of time in the order of `blocks`, so every scene reaches every
    split. Frames within `gap` seconds after a cut are dropped, because they nearly repeat the
    frame before the cut. Excluded files and frames not kept never get a split.
    """
    clips: dict[str, list[Sampled]] = {}
    for row in rows:
        if row.status == KEPT and row.name not in excluded:
            clips.setdefault(row.clip, []).append(row)
    splits: dict[str, str] = {}
    for frames in clips.values():
        frames.sort(key=lambda r: r.second)
        start, used = 0, 0.0
        for number, (split, share) in enumerate(blocks):
            used += share
            end = len(frames) if number == len(blocks) - 1 else int(len(frames) * used)
            for row in frames[start:end]:
                if number == 0 or row.second >= frames[start].second + gap:
                    splits[row.name] = split
            start = end
    return splits
