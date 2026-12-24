"""Export trained weights to a LiteRT model. Backlog P3-04 and P3-06.

Runs under Linux only, because litert-torch is Linux only, D-018. On Windows the
module still imports so the CLI can explain the situation. The exported file takes
a normalised 1 by 3 by 224 by 224 float input and returns logits. The app applies
the temperature from the calibration report before comparing with the threshold.
Int8 quantisation is a later step once real data exists to calibrate it on, and
the report says which it is.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

from roshni_train.data import IMAGE_SIZE
from roshni_train.train import build_model


def load_model(
    weights: Path, num_classes: int, backbone: str = "mobilenet_v3_small"
) -> torch.nn.Module:
    model = build_model(num_classes, pretrained=False, backbone=backbone)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    return model


def read_names(path: Path, classes: list[str]) -> dict[str, dict[str, str]]:
    """Urdu names for the classes, from a CSV with id, urdu, transliteration, signed_off.

    Rows for classes the model does not have are ignored. A class with no Urdu name gets
    no entry, and the app never speaks a class without one, D-034.
    """
    import csv

    with path.open(encoding="utf-8", newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    return {
        c: {"urdu": rows[c]["urdu"].strip(), "transliteration": rows[c]["transliteration"].strip()}
        for c in classes
        if c in rows and rows[c]["urdu"].strip()
    }


def merge_metadata(
    report: dict[str, Any], calibration: dict[str, Any] | None, names: dict[str, dict[str, str]]
) -> dict[str, Any]:
    """Calibration and names folded into the export report the app reads. Pure."""
    out = dict(report)
    if calibration is not None:
        chosen = calibration.get("chosen")
        high = calibration.get("high")
        out["temperature"] = calibration["temperature"]
        out["threshold"] = None if chosen is None else chosen["threshold"]
        out["high_threshold"] = None if high is None else high["threshold"]
        out["known_accuracy"] = None if chosen is None else chosen["known_accuracy"]
        out["unknown_rejected"] = None if chosen is None else chosen["unknown_rejected"]
    if names:
        out["names"] = names
        out["names_missing"] = [c for c in out["classes"] if c not in names]
    return out


def export(
    weights: Path,
    classes: list[str],
    out: Path,
    calibration: Path | None = None,
    backbone: str = "mobilenet_v3_small",
    names: Path | None = None,
) -> dict[str, Any]:
    """Convert to LiteRT and write the metadata the app reads next to it.

    The metadata JSON carries the class list, the model digest for the integrity check,
    and, when a calibration report is given, the temperature and reject threshold.
    Raises RuntimeError with a plain message when not on Linux.
    """
    if sys.platform != "linux":
        raise RuntimeError("export runs under Linux only, use WSL, see docs/DECISIONS.md D-018")
    import litert_torch

    model = load_model(weights, len(classes), backbone)
    sample = (torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE),)
    edge_model = litert_torch.convert(model, sample)
    edge_model.export(str(out))
    check = edge_model(*sample)
    expected = model(*sample).detach().numpy()
    report: dict[str, Any] = {
        "weights_digest": hashlib.sha256(weights.read_bytes()).hexdigest()[:16],
        "model_digest": hashlib.sha256(out.read_bytes()).hexdigest(),
        "classes": classes,
        "backbone": backbone,
        "input": [1, 3, IMAGE_SIZE, IMAGE_SIZE],
        "quantisation": "none, float32",
        "max_abs_difference_vs_torch": float(abs(check - expected).max()),
        "bytes": out.stat().st_size,
    }
    cal = None if calibration is None else json.loads(calibration.read_text(encoding="utf-8"))
    report = merge_metadata(report, cal, {} if names is None else read_names(names, classes))
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
