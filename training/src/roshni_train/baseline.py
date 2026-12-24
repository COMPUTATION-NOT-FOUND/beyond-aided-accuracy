"""Run someone else's exported model on our splits. Backlog P4-11, D-041.

The sample ResNet50V2 came with no labels and no preprocessing notes, so both are
inputs here. The labels file has one line per model output, in output order, written in
our class ids, pkr_500_front for example. A line of `unknown` marks an output with no
class of ours. Known accuracy and unknown rejection are reported apart, at the same
thresholds for every model, so the comparison with ours is fair. Images load upright and
shrunk exactly as ours do in training.

Interpreter loading needs ai-edge-litert, which installs with the export group under
Linux. Everything else is plain numpy and tested with a fake model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from roshni_train import metrics
from roshni_train.data import load_image
from roshni_train.manifest import UNKNOWN, Manifest

Predict = Callable[[np.ndarray], np.ndarray]
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image: Image.Image, mode: str, layout: str, size: int = 224) -> np.ndarray:
    """One image as a batch of one. Modes imagenet, resnet_v2 and unit. Layouts nhwc, nchw."""
    pixels = np.asarray(
        image.convert("RGB").resize((size, size), Image.Resampling.BOX), dtype=np.float32
    )
    if mode == "imagenet":
        x = (pixels / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    elif mode == "resnet_v2":
        x = pixels / 127.5 - 1.0
    elif mode == "unit":
        x = pixels / 255.0
    else:
        raise ValueError(f"preprocess {mode} is not imagenet, resnet_v2 or unit")
    if layout == "nchw":
        x = x.transpose(2, 0, 1)
    elif layout != "nhwc":
        raise ValueError(f"layout {layout} is not nhwc or nchw")
    batch: np.ndarray = x[np.newaxis].astype(np.float32)
    return batch


def as_probabilities(output: np.ndarray) -> np.ndarray:
    """Softmax unless the output already sums to one, as the sample's does."""
    row = output.reshape(-1).astype(np.float64)
    if np.all(row >= 0) and abs(row.sum() - 1.0) < 1e-3:
        return row
    shifted = np.exp(row - row.max())
    probabilities: np.ndarray = shifted / shifted.sum()
    return probabilities


def read_labels(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass(frozen=True)
class BaselineReport:
    known_accuracy: float
    known_value_accuracy: float | None
    rejection: list[dict[str, float]]
    known_count: int
    unknown_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "known_accuracy": self.known_accuracy,
            "known_value_accuracy": self.known_value_accuracy,
            "rejection": self.rejection,
            "known_count": self.known_count,
            "unknown_count": self.unknown_count,
        }


def evaluate(
    predict: Predict,
    labels: Sequence[str],
    manifest: Manifest,
    root: Path,
    mode: str,
    layout: str,
    split: str = "val",
) -> BaselineReport:
    """Known rows from `split` and every unknown row, scored by the foreign model."""

    def score(rows_split: str) -> tuple[list[str], list[str], list[float]]:
        truths, guesses, tops = [], [], []
        for r in manifest.split(rows_split):
            image = load_image(root / r.path)
            p = as_probabilities(predict(preprocess(image, mode, layout)))
            if len(p) != len(labels):
                raise ValueError(f"model gives {len(p)} outputs, labels file has {len(labels)}")
            truths.append(r.label)
            guesses.append(labels[int(p.argmax())])
            tops.append(float(p.max()))
        return truths, guesses, tops

    truth, guess, top = score(split)
    _, unknown_guess, unknown_top = score(UNKNOWN)
    known = len(truth)
    hits = [t == g for t, g in zip(truth, guess, strict=True)]
    values = [metrics.denomination(t) for t in truth]
    value_accuracy = None
    if known and all(v is not None for v in values):
        same = [metrics.denomination(g) == v for g, v in zip(guess, values, strict=True)]
        value_accuracy = float(np.mean(same))
    rejection = []
    for threshold in THRESHOLDS:
        kept = [h for h, t in zip(hits, top, strict=True) if t >= threshold]
        unknown_rejected = [
            t < threshold or g == UNKNOWN for g, t in zip(unknown_guess, unknown_top, strict=True)
        ]
        rejection.append(
            {
                "threshold": threshold,
                "known_rejected": 1 - len(kept) / known if known else 0.0,
                "known_accuracy_when_kept": float(np.mean(kept)) if kept else 0.0,
                "unknown_rejected": float(np.mean(unknown_rejected)) if unknown_rejected else 0.0,
            }
        )
    return BaselineReport(
        known_accuracy=float(np.mean(hits)) if known else 0.0,
        known_value_accuracy=value_accuracy,
        rejection=rejection,
        known_count=known,
        unknown_count=len(unknown_top),
    )


def tflite_predictor(model: Path) -> Predict:  # pragma: no cover, needs ai-edge-litert on Linux
    """A predict function over a LiteRT interpreter. Linux only, D-018."""
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(model))
    interpreter.allocate_tensors()
    source = interpreter.get_input_details()[0]["index"]
    sink = interpreter.get_output_details()[0]["index"]

    def predict(batch: np.ndarray) -> np.ndarray:
        interpreter.set_tensor(source, batch)
        interpreter.invoke()
        out: np.ndarray = interpreter.get_tensor(sink)
        return out

    return predict
