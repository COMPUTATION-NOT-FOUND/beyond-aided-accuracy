"""Offline OCR with PP-OCRv6, the reference for the app's Kotlin port. Plan of 2026-10-26.

ML Kit reads Latin text but is closed, logs usage to Google, and took 244 to 840 ms a frame
on the Galaxy A21s, LOOKUP MLKIT-LATENCY. PP-OCRv6 is Apache-2.0, ships official ONNX files,
and its tiny tier is 1.8 MB for detection and 4.5 MB for recognition, arXiv 2606.13108.

The pipeline follows PaddleOCR's own inference steps so the numbers here match what the
phone will do.

    detect     resize so the long side is max_side, both sides a multiple of 32,
               ImageNet mean and deviation on BGR, DB probability map out
    boxes      threshold the map, one box per connected region, score it on the map,
               grow it by the DB unclip distance. Axis aligned, or the minimum area
               rectangle when rotated is set
    recognise  each crop resized to height 48, width by its aspect ratio, scaled to -1 to 1,
               CTC greedy decode with the dictionary in inference.yml

Pure parts, the box finder and the decoder, take numpy arrays so they are tested without
a model.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
REC_HEIGHT = 48
REC_MIN_WIDTH = 320
# PP-OCRv6's own DBPostProcess values, from the detector's inference.yml.
DB_THRESH = 0.2
DB_BOX_THRESH = 0.4
DB_UNCLIP = 1.4
MIN_BOX_SIDE = 3


@dataclass(frozen=True)
class Box:
    """A text region in image pixels, as four corners clockwise from top left."""

    corners: tuple[tuple[float, float], ...]
    score: float

    @property
    def left(self) -> float:
        return min(x for x, _ in self.corners)

    @property
    def top(self) -> float:
        return min(y for _, y in self.corners)


@dataclass(frozen=True)
class Line:
    text: str
    confidence: float
    box: Box


def det_input(image_bgr: np.ndarray, max_side: int) -> tuple[np.ndarray, float, float]:
    """The detector tensor, 1 x 3 x H x W, and the scale back to the image in x and y.
    The long side becomes max_side, so small photos are enlarged as well as large ones shrunk."""
    import cv2

    h, w = image_bgr.shape[:2]
    scale = max_side / max(h, w)
    # Halves round up, as Kotlin's roundToInt does, so the phone gets the same size.
    nh = max(32, math.floor(h * scale / 32 + 0.5) * 32)
    nw = max(32, math.floor(w * scale / 32 + 0.5) * 32)
    resized = cv2.resize(image_bgr, (nw, nh)).astype(np.float32) / 255.0
    tensor = ((resized - DET_MEAN) / DET_STD).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(tensor, dtype=np.float32), w / nw, h / nh


def _unclip_distance(width: float, height: float) -> float:
    """DB's unclip distance for a rectangle, area times ratio over perimeter."""
    return width * height * DB_UNCLIP / max(2 * (width + height), 1e-6)


def db_boxes(
    prob: np.ndarray, sx: float, sy: float, rotated: bool = False, max_boxes: int = 200
) -> list[Box]:
    """Text boxes from a DB probability map, in image pixels. sx and sy map back to the image."""
    import cv2

    mask = (prob > DB_THRESH).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    boxes: list[Box] = []
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        if min(w, h) < MIN_BOX_SIDE:
            continue
        region = labels[y : y + h, x : x + w] == i
        score = float(prob[y : y + h, x : x + w][region].mean())
        if score < DB_BOX_THRESH:
            continue
        if rotated:
            ys, xs = np.nonzero(region)
            points = np.stack([xs + x, ys + y], axis=1).astype(np.float32)
            (cx, cy), (rw, rh), angle = cv2.minAreaRect(points)
            d = _unclip_distance(rw, rh)
            rect = ((cx, cy), (rw + 2 * d, rh + 2 * d), angle)
            pts = cv2.boxPoints(rect)
            order = _clockwise(pts)
        else:
            d = _unclip_distance(w, h)
            x0, y0, x1, y1 = x - d, y - d, x + w + d, y + h + d
            order = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        corners = tuple(
            (min(max(px * sx, 0.0), prob.shape[1] * sx), min(max(py * sy, 0.0), prob.shape[0] * sy))
            for px, py in order
        )
        boxes.append(Box(corners, score))
        if len(boxes) >= max_boxes:
            break
    return boxes


def _clockwise(pts: np.ndarray) -> list[tuple[float, float]]:
    """Four points ordered top left, top right, bottom right, bottom left."""
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    return [(float(p[0]), float(p[1])) for p in (tl, tr, br, bl)]


def crop(image_bgr: np.ndarray, box: Box) -> np.ndarray:
    """The box straightened into an upright crop. Tall crops are turned, as PaddleOCR does."""
    import cv2

    pts = np.array(box.corners, dtype=np.float32)
    width = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    height = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    width, height = max(width, 1), max(height, 1)
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    out = cv2.warpPerspective(
        image_bgr,
        cv2.getPerspectiveTransform(pts, target),
        (width, height),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    if height / width >= 1.5:
        out = np.rot90(out)
    return out


def rec_input(crops: list[np.ndarray]) -> np.ndarray:
    """One batch, N x 3 x 48 x W, W from the widest aspect ratio, scaled to -1 to 1."""
    import cv2

    ratio = max([REC_MIN_WIDTH / REC_HEIGHT] + [c.shape[1] / max(c.shape[0], 1) for c in crops])
    width = math.ceil(REC_HEIGHT * ratio)
    batch = np.zeros((len(crops), 3, REC_HEIGHT, width), dtype=np.float32)
    for i, c in enumerate(crops):
        w = min(width, math.ceil(REC_HEIGHT * c.shape[1] / max(c.shape[0], 1)))
        resized = cv2.resize(c, (max(w, 1), REC_HEIGHT)).astype(np.float32) / 255.0
        batch[i, :, :, :w] = ((resized - 0.5) / 0.5).transpose(2, 0, 1)
    return batch


def ctc_decode(
    probs: np.ndarray, characters: list[str], allowed: np.ndarray | None = None
) -> list[tuple[str, float]]:
    """Greedy CTC. Index 0 is blank, repeats collapse. Confidence is the mean kept probability.
    allowed, a boolean mask over the classes, limits the choice to those characters and blank."""
    if allowed is not None:
        probs = np.where(allowed[None, None, :], probs, 0.0)
    out = []
    for seq in probs:
        idx = seq.argmax(axis=1)
        best = seq.max(axis=1)
        chars, scores, last = [], [], 0
        for i, p in zip(idx, best, strict=True):
            if i != 0 and i != last:
                chars.append(characters[i] if i < len(characters) else "")
                scores.append(float(p))
            last = i
        out.append(("".join(chars), float(np.mean(scores)) if scores else 0.0))
    return out


def characters_from(yml: Path, classes: int) -> list[str]:
    """blank, the dictionary, then a space when the model has one more class, as PaddleOCR does."""
    import yaml

    with yml.open(encoding="utf-8") as f:
        chars = list(yaml.safe_load(f)["PostProcess"]["character_dict"])
    full = ["", *chars]
    if classes == len(full) + 1:
        full.append(" ")
    if classes != len(full):
        raise ValueError(f"model has {classes} classes, dictionary gives {len(full)}")
    return full


def is_printable_ascii(c: str) -> bool:
    return len(c) == 1 and 32 <= ord(c) < 127


def ascii_classes(characters: list[str]) -> list[int]:
    """Blank, then every class that decodes to printable ASCII, in model order."""
    return [i for i, c in enumerate(characters) if i == 0 or is_printable_ascii(c)]


def trimmed_dictionary(characters: list[str], keep: list[int]) -> list[str]:
    """The inference.yml dictionary of a trimmed model. A trailing space stays implicit,
    as PaddleOCR adds it when the model has one more class than the dictionary."""
    kept = [characters[i] for i in keep[1:]]
    if kept and kept[-1] == " " and characters[-1] == " ":
        kept = kept[:-1]
    return kept


def trim_head(src: Path, dst: Path) -> int:  # pragma: no cover, needs onnx and the model
    """D-069. A copy of the recogniser whose last layer keeps only blank and printable ASCII.

    The app decodes ASCII only, so the other 18 thousand columns of the last MatMul were
    computed, softmaxed and copied for nothing. Same PP-OCRv6 weights, fewer columns. The
    softmax now spreads over 96 classes, so confidences move a little. Scored on the 500
    photo set before shipping, docs/reports/2026-10-26-ocr.md. Returns the class count.
    """
    import onnx
    import yaml
    from onnx import numpy_helper

    model = onnx.load(src / "inference.onnx")
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    producer = {o: n for n in graph.node for o in n.output}
    node = producer[graph.output[0].name]
    if node.op_type != "Softmax":
        raise ValueError(f"recogniser ends in {node.op_type}, not Softmax")

    def back(name: str) -> Any:  # noqa: ANN401, onnx has no type stubs here
        n = producer[name]
        while n.op_type == "Identity":
            n = producer[n.input[0]]
        return n

    add = back(node.input[0])
    matmul = back(add.input[0])
    if add.op_type != "Add" or matmul.op_type != "MatMul":
        raise ValueError("recogniser head is not MatMul then Add")

    def tensor(name: str) -> Any:  # noqa: ANN401, onnx has no type stubs here
        # v6 keeps weights as initializers, v5 as Constant nodes (D-102).
        if name in inits:
            return inits[name]
        return next(a.t for a in producer[name].attribute if a.name == "value")

    weight, bias = tensor(matmul.input[1]), tensor(add.input[1])
    w, b = numpy_helper.to_array(weight), numpy_helper.to_array(bias)
    with (src / "inference.yml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    characters = characters_from(src / "inference.yml", int(w.shape[1]))
    keep = ascii_classes(characters)
    weight.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(w[:, keep]), weight.name))
    bias.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(b[keep]), bias.name))
    graph.output[0].type.tensor_type.shape.dim[-1].dim_value = len(keep)
    # Stored shapes inside the head still say the old class count, so drop them.
    old = int(w.shape[1])
    stale = [
        v
        for v in graph.value_info
        if v.type.tensor_type.shape.dim and v.type.tensor_type.shape.dim[-1].dim_value == old
    ]
    for v in stale:
        graph.value_info.remove(v)
    dst.mkdir(parents=True, exist_ok=True)
    onnx.save(model, dst / "inference.onnx")
    config["PostProcess"]["character_dict"] = trimmed_dictionary(characters, keep)
    (dst / "inference.yml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return len(keep)


class PaddleOcr:  # pragma: no cover, needs the models
    """Detection then recognition with onnxruntime on the CPU."""

    def __init__(self, det: Path, rec: Path, threads: int = 4) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.det = ort.InferenceSession(
            str(det / "inference.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.rec = ort.InferenceSession(
            str(rec / "inference.onnx"), options, providers=["CPUExecutionProvider"]
        )
        classes = int(self.rec.get_outputs()[0].shape[-1])
        self.characters = characters_from(rec / "inference.yml", classes)
        self.allowed: np.ndarray | None = None

    def ascii_only(self) -> None:
        """Decode printable ASCII only, the characters the app can speak."""
        self.allowed = np.array(
            [i == 0 or (len(c) == 1 and 32 <= ord(c) < 127) for i, c in enumerate(self.characters)]
        )

    def read(
        self, image_bgr: np.ndarray, max_side: int = 960, rotated: bool = False, batch: int = 8
    ) -> tuple[list[Line], dict[str, float]]:
        started = time.perf_counter()
        tensor, sx, sy = det_input(image_bgr, max_side)
        prob = self.det.run(None, {self.det.get_inputs()[0].name: tensor})[0][0, 0]
        boxes = db_boxes(prob, sx, sy, rotated)
        detected = time.perf_counter()
        boxes.sort(key=lambda b: (round(b.top / 20), b.left))
        lines: list[Line] = []
        for start in range(0, len(boxes), batch):
            chunk = boxes[start : start + batch]
            crops = [crop(image_bgr, b) for b in chunk]
            probs = self.rec.run(None, {self.rec.get_inputs()[0].name: rec_input(crops)})[0]
            for b, (text, conf) in zip(
                chunk, ctc_decode(probs, self.characters, self.allowed), strict=True
            ):
                if text.strip():
                    lines.append(Line(text, conf, b))
        done = time.perf_counter()
        return lines, {"det_ms": (detected - started) * 1000, "rec_ms": (done - detected) * 1000}


def words_of(lines: list[Any], min_confidence: float = 0.0) -> list[str]:
    """Lower case words from recognised lines, for scoring against a word list."""
    return [
        w for line in lines if line.confidence >= min_confidence for w in line.text.lower().split()
    ]
