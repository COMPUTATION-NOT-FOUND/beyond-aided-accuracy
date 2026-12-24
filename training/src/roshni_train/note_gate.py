"""The gate for the note finder, D-073. It decides as the app decides and scores the answers.

`decide` mirrors NoteHandler.answer. MARGIN, JUMBLE, INSIDE, TWINS, the crop and the finder's
NMS must match the app.
Fractions survive the app's square squash, so a crop from the 640 square scene and a crop from
the real frame reach the classifier's own square squash as the same picture, only sharper on
the phone.

Three things are measured.

    notes     each note named right, named wrong, not sure, or never reached
    totals    a total is short when it leaves out a note, and wrong in value when it names
              a note that is not there. Only the second fails the gate, because the app
              says the total covers the notes it can see
    unknowns  a photo with no note must get no value at all
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

Box = tuple[float, float, float, float]
Reader = Callable[[np.ndarray], int | None]

MARGIN = 0.05
JUMBLE = 0.3
INSIDE = 0.5
TWINS = 0.05
ALIGN = 0.6
GAP = 0.15
NOTE_MIN = 1.7
NOTE_MAX = 2.8
NMS = 0.7
MIN_SCORE = 0.6
MATCH = 0.5
CLEAR_VISIBLE = 0.9
MIN_RIGHT = 0.95
MAX_WRONG = 0.01


@dataclass(frozen=True)
class Verdict:
    """`whole` read the full frame, `spread` asked to move notes, `several` read each box."""

    path: str
    boxes: tuple[Box, ...]
    amounts: tuple[int | None, ...]


def overlap(a: Box, b: Box) -> float:
    """Intersection over union, as YoloRows.overlap."""
    w = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    h = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def inside(a: Box, b: Box) -> float:
    """The share of the smaller box that lies inside the larger."""
    w = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    h = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller if smaller > 0 else 0.0


def jumbled(boxes: list[Box]) -> bool:
    return any(
        overlap(boxes[i], boxes[j]) > JUMBLE or inside(boxes[i], boxes[j]) > INSIDE
        for i in range(len(boxes))
        for j in range(i + 1, len(boxes))
    )


def without_twins(boxes: Sequence[Box], amounts: Sequence[int | None]) -> tuple[int | None, ...]:
    """Each amount, or None when a touching box read the same value."""
    return tuple(
        None
        if any(
            j != i and amounts[j] == a and overlap(boxes[i], boxes[j]) > TWINS
            for j in range(len(amounts))
        )
        else a
        for i, a in enumerate(amounts)
    )


def crop(image: np.ndarray, box: Box) -> np.ndarray:
    """The box with its margin, as NoteHandler.crop and RgbaFrame.uprightCrop."""
    h, w = image.shape[:2]
    pad_x, pad_y = (box[2] - box[0]) * MARGIN, (box[3] - box[1]) * MARGIN
    left, right = min(max(box[0] - pad_x, 0.0), 1.0), min(max(box[2] + pad_x, 0.0), 1.0)
    top, bottom = min(max(box[1] - pad_y, 0.0), 1.0), min(max(box[3] + pad_y, 0.0), 1.0)
    x0, y0 = min(int(left * w), w - 1), min(int(top * h), h - 1)
    x1, y1 = max(int(right * w), x0 + 1), max(int(bottom * h), y0 + 1)
    return image[y0:y1, x0:x1]


def _one_note(a: Box, b: Box, aspect: float) -> bool:
    """D-095. Two boxes that are one note cut in two by a finger, as NoteHandler.oneNote."""
    if overlap(a, b) > JUMBLE or inside(a, b) > INSIDE:
        return False
    across = min(a[3], b[3]) - max(a[1], b[1])
    along = min(a[2], b[2]) - max(a[0], b[0])
    min_h, min_w = min(a[3] - a[1], b[3] - b[1]), min(a[2] - a[0], b[2] - b[0])
    side_by_side = across >= ALIGN * min_h and -along <= GAP * min_w
    stacked = along >= ALIGN * min_w and -across <= GAP * min_h
    w = (max(a[2], b[2]) - min(a[0], b[0])) * aspect
    h = max(a[3], b[3]) - min(a[1], b[1])
    ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0.0
    return (side_by_side or stacked) and NOTE_MIN <= ratio <= NOTE_MAX


def merge_split(boxes: list[Box], aspect: float) -> list[Box]:
    """D-095. Joins boxes split by a finger, as NoteHandler.mergeSplit. Aspect is w over h."""
    out = list(boxes)
    joined = True
    while joined:
        joined = False
        pairs = ((i, j) for i in range(len(out)) for j in range(i + 1, len(out)))
        for i, j in pairs:
            if _one_note(out[i], out[j], aspect):
                a, b = out[i], out[j]
                out[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                del out[j]
                joined = True
                break
    return out


def decide(image: np.ndarray, boxes: list[Box], read: Reader) -> Verdict:
    """What the app does with boxes already past the finder's cut."""
    h, w = image.shape[:2]
    boxes = merge_split(boxes, w / max(h, 1))
    if len(boxes) < 2:
        amount = read(crop(image, boxes[0])) if boxes else None
        return Verdict("whole", tuple(boxes), (amount if amount is not None else read(image),))
    if jumbled(boxes):
        return Verdict("spread", tuple(boxes), ())
    ordered = sorted(boxes, key=lambda b: b[0] + b[2])
    amounts = without_twins(ordered, [read(crop(image, b)) for b in ordered])
    return Verdict("several", tuple(ordered), amounts)


def pair_up(boxes: tuple[Box, ...], truth: list[Box]) -> dict[int, int]:
    """Found box to true note, best overlaps first, each used once."""
    pairs = sorted(
        ((overlap(b, t), i, j) for i, b in enumerate(boxes) for j, t in enumerate(truth)),
        reverse=True,
    )
    taken: dict[int, int] = {}
    for score, i, j in pairs:
        if score >= MATCH and i not in taken and j not in taken.values():
            taken[i] = j
    return taken


def _score_whole(amount: int | None, values: list[int]) -> Counter[str]:
    out: Counter[str] = Counter()
    if not values:
        out["empty_said" if amount is not None else "empty_refused"] += 1
    elif len(values) == 1:
        out["unsure" if amount is None else "right" if amount == values[0] else "wrong"] += 1
    else:
        out["unreached"] += len(values)
        out["one_said_for_many"] += amount is not None
    return out


def _score_several(verdict: Verdict, values: list[int], truth: list[Box]) -> Counter[str]:
    out: Counter[str] = Counter()
    pairs = pair_up(verdict.boxes, truth)
    for i, amount in enumerate(verdict.amounts):
        if i not in pairs:
            out["ghost_said" if amount is not None else "ghost_unsure"] += 1
        elif amount is None:
            out["unsure"] += 1
            out[f"unsure_{values[pairs[i]]}"] += 1
        else:
            outcome = "right" if amount == values[pairs[i]] else "wrong"
            out[outcome] += 1
            out[f"{outcome}_{values[pairs[i]]}"] += 1
    out["unreached"] += len(values) - len(pairs)
    if all(a is not None for a in verdict.amounts):
        out["totals"] += 1
        said = Counter(a for a in verdict.amounts if a is not None)
        there = Counter(values)
        out["totals_wrong"] += said != there
        out["totals_short"] += said != there and not said - there
        out["totals_value"] += bool(said - there)
    return out


def score(verdict: Verdict, notes: list[dict[str, Any]]) -> Counter[str]:
    """Counts for one scene. `notes` holds value and box for each note really visible."""
    values = [int(n["value"]) for n in notes]
    out: Counter[str] = Counter(notes=len(values))
    if verdict.path == "whole":
        out.update(_score_whole(verdict.amounts[0], values))
    elif verdict.path == "spread":
        out["spread"] += len(values)
    else:
        out.update(_score_several(verdict, values, [tuple(n["box"]) for n in notes]))
    return out


def groups_of(record: dict[str, Any]) -> list[str]:
    """The scene's own layout, and `clear` when two or more notes lie apart in plain view."""
    notes = record["notes"]
    clear = (
        len(notes) >= 2
        and not record["hidden"]
        and all(n["visible"] >= CLEAR_VISIBLE for n in notes)
    )
    return ["all", record["layout"], *(["clear"] if clear else [])]


def rates(counts: Counter[str]) -> dict[str, float]:
    notes = counts["notes"] or 1
    return {
        "right": counts["right"] / notes,
        "wrong": counts["wrong"] / notes,
        "unsure": counts["unsure"] / notes,
        "spread": counts["spread"] / notes,
        "unreached": counts["unreached"] / notes,
    }


def passed(groups: dict[str, Counter[str]]) -> dict[str, bool]:
    """Right is judged on notes in plain view. Wrong and totals are judged on every scene."""
    clear, every = rates(groups["clear"]), rates(groups["all"])
    return {
        "right": clear["right"] >= MIN_RIGHT,
        "wrong": every["wrong"] < MAX_WRONG,
        "totals": groups["all"]["totals_value"] == 0,
    }


def find_with(
    weights: Path, min_score: float, imgsz: int = 320
) -> Callable[[np.ndarray], list[Box]]:  # pragma: no cover
    """The finder as the app runs it, same size, same floor, same NMS overlap."""
    from ultralytics.models import YOLO

    model: Any = YOLO(str(weights))

    def find(image: np.ndarray) -> list[Box]:
        result = model.predict(image, imgsz=imgsz, conf=min_score, iou=NMS, verbose=False)[0]
        if result.boxes is None:
            return []
        return [(float(a), float(b), float(c), float(d)) for a, b, c, d in result.boxes.xyxyn]

    return find


def reader_for(run: Path) -> Reader:  # pragma: no cover
    """The classifier as the app runs it, on the higher calibrated cut."""
    import torch
    from PIL import Image

    from roshni_train import train
    from roshni_train.data import to_tensor

    meta = json.loads((run / "notes.json").read_text(encoding="utf-8"))
    cal = json.loads((run / "calibration.json").read_text(encoding="utf-8"))
    classes = meta["classes"]
    model = train.build_model(len(classes), pretrained=False, backbone=meta["backbone"])
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model = model.eval().cuda()
    temperature, cut = cal["temperature"], cal["high"]["threshold"]

    def read(image: np.ndarray) -> int | None:
        rgb = Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))
        with torch.no_grad():
            logits = model(to_tensor(rgb)[None].cuda())[0]
        scores = torch.softmax(logits / temperature, dim=0)
        top = int(scores.argmax())
        return int(classes[top].split("_")[1]) if float(scores[top]) >= cut else None

    return read


def run_gate(
    dataset: Path,
    weights: Path,
    classifier: Path,
    unknowns: list[Path],
    min_score: float = MIN_SCORE,
) -> dict[str, Any]:  # pragma: no cover
    """Scores every test scene, then every photo with no note."""
    from roshni_train.note_detect import read_image

    find, read = find_with(weights, min_score), reader_for(classifier)
    groups: dict[str, Counter[str]] = {"all": Counter(), "clear": Counter()}
    for record in json.loads((dataset / "scenes.json").read_text(encoding="utf-8")):
        image = read_image(dataset / record["file"])
        if image is None:
            continue
        counts = score(decide(image, find(image), read), record["notes"])
        for group in groups_of(record):
            groups.setdefault(group, Counter()).update(counts)
    refused = {"chain": 0, "whole": 0, "photos": 0, "several_path": 0}
    for path in unknowns:
        image = read_image(path)
        if image is None:
            continue
        verdict = decide(image, find(image), read)
        refused["photos"] += 1
        refused["several_path"] += verdict.path == "several"
        refused["chain"] += all(a is None for a in verdict.amounts)
        refused["whole"] += read(image) is None
    return {
        "groups": {k: {**dict(v), **rates(v)} for k, v in sorted(groups.items())},
        "unknowns": refused,
        "passed": passed(groups),
    }
