"""Phone video clips to manifest rows. Backlog P4-07, D-036.

One clip per item per condition. Two frames a second are kept, resized so the long
side is 640, and written as JPEG under the dataset root. The clip is the group, so its
frames never land in two splits, and splits are dealt by clip with the same code that
splits public sets, D-040.

The file name carries the label, written in lower case with underscores.

    <label>_<condition>_<nn>.mp4      pkr_5000_front_worn_01.mp4
    <label>_<nn>.mp4                  shan_biryani_front_02.mp4, condition normal
    unknown_<what>_<nn>.mp4           unknown_receipt_01.mp4, goes to the unknown split

Condition words from the shoot map onto the manifest's conditions, clean is normal,
dirty is worn, lowlight is dark. A name that does not parse stops the run and names the
file, because a silently mislabelled clip poisons sixty frames at once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from roshni_train.manifest import CONDITIONS, OWN, UNKNOWN, Manifest, Row

FRAMES_PER_SECOND = 2.0
LONG_SIDE = 640
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v")
CONDITION_WORDS = {
    **{c: c for c in CONDITIONS},
    "clean": "normal",
    "dirty": "worn",
    "lowlight": "dark",
}
NAME = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


class ClipNameError(ValueError):
    """A clip name does not follow the pattern. The message names the file."""


@dataclass(frozen=True)
class ClipName:
    label: str
    condition: str
    stem: str


def parse_name(path: Path) -> ClipName:
    stem = path.stem.lower()
    parts = stem.split("_")
    if not NAME.match(stem) or len(parts) < 2 or not parts[-1].isdigit():
        raise ClipNameError(
            f"{path.name}: expected <label>_<condition>_<nn>, lower case, ending in a number"
        )
    body = parts[:-1]
    condition = "normal"
    if len(body) > 1 and body[-1] in CONDITION_WORDS:
        condition = CONDITION_WORDS[body.pop()]
    label = UNKNOWN if body[0] == UNKNOWN else "_".join(body)
    return ClipName(label=label, condition=condition, stem=stem)


def resize_long_side(image: Image.Image, long_side: int = LONG_SIDE) -> Image.Image:
    scale = long_side / max(image.size)
    if scale >= 1:
        return image
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.Resampling.BOX)


def sample_frames(clip: Path, rate: float = FRAMES_PER_SECOND) -> list[Image.Image]:
    """Every frame at or after each 1/rate second mark. Orientation follows the clip."""
    import cv2

    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise ClipNameError(f"{clip.name}: cannot be decoded")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frames: list[Image.Image] = []
    index = 0
    next_mark = 0.0
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if index / fps >= next_mark:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(resize_long_side(Image.fromarray(rgb)))
                next_mark += 1.0 / rate
            index += 1
    finally:
        capture.release()
    return frames


def clips_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)


def extract(
    clips: Path, root: Path, existing: Manifest, rate: float = FRAMES_PER_SECOND
) -> tuple[Manifest, list[str]]:
    """Frames for every clip not already in the manifest. Returns the merged manifest.

    New rows carry split train, or unknown for unknown clips. The caller deals splits.
    The second value lists what happened to each clip, one line each.
    """
    names = [parse_name(p) for p in clips_in(clips)]
    done = {r.group for r in existing.rows}
    rows = list(existing.rows)
    log: list[str] = []
    for clip, name in zip(clips_in(clips), names, strict=True):
        if name.stem in done:
            log.append(f"{clip.name}: already in the manifest, skipped")
            continue
        out = root / "frames" / name.stem
        out.mkdir(parents=True, exist_ok=True)
        frames = sample_frames(clip, rate)
        for i, frame in enumerate(frames):
            relative = f"frames/{name.stem}/{i:04d}.jpg"
            frame.save(root / relative, quality=90)
            split = UNKNOWN if name.label == UNKNOWN else "train"
            rows.append(Row(relative, name.label, name.condition, split, False, OWN, name.stem))
        log.append(f"{clip.name}: {len(frames)} frames, label {name.label}, {name.condition}")
    return Manifest(tuple(rows)), log
