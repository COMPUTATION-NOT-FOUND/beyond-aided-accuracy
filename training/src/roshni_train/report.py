"""A training run written up as markdown for docs/reports. Backlog P3-05 and P4-04.

Reads train_report.json and, when present, calibration.json from a run folder. Known set
accuracy and unknown rejection are always two numbers, D-044, and the held out numbers
are the ones meant for the paper. Pure Python, no torch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def percent(value: object) -> str:
    return "n/a" if not isinstance(value, int | float) else f"{100 * value:.1f}%"


def times(n: int) -> str:
    return "once" if n == 1 else f"{n} times"


def worst_confusions(
    matrix: list[list[int]], classes: list[str], top: int = 5
) -> list[tuple[str, str, int]]:
    """The largest off diagonal cells, true class first."""
    cells = [
        (classes[t], classes[p], n)
        for t, row in enumerate(matrix)
        for p, n in enumerate(row)
        if t != p and n > 0
    ]
    return sorted(cells, key=lambda c: (-c[2], c[0], c[1]))[:top]


def point_row(name: str, point: dict[str, Any] | None) -> str:
    if point is None:
        return f"| {name} | none | | | | |"
    return (
        f"| {name} | {point['threshold']:.3f} | {percent(point['known_accuracy'])} | "
        f"{percent(point['known_rejected'])} | {percent(point.get('accepted_precision'))} | "
        f"{percent(point['unknown_rejected'])} |"
    )


def render(train: dict[str, Any], calibration: dict[str, Any] | None, title: str) -> str:
    classes = list(train["classes"])
    config = train["config"]
    lines = [
        f"# {title}",
        "",
        f"Backbone {config['backbone']}, {train['epochs_run']} epochs in {train['seconds']} s, "
        f"{len(classes)} classes, manifest digest {train['manifest_digest']}, "
        f"weights digest {train['weights_digest']}.",
        "",
        "## Known items",
        "",
        "| Measure | Validation | Test |",
        "|---|---|---|",
        f"| Accuracy, top class | {percent(train['best_val_accuracy'])} | "
        f"{percent(train.get('test_accuracy'))} |",
    ]
    if train.get("val_denomination_accuracy") is not None:
        lines.append(
            f"| Note value right, side ignored | {percent(train['val_denomination_accuracy'])} | "
            f"{percent(train.get('test_denomination_accuracy'))} |"
        )
    for source, value in sorted(train.get("test_accuracy_by_source", {}).items()):
        lines.append(f"| Test accuracy from {source} | | {percent(value)} |")
    matrix = train.get("test_confusion_matrix") or train["val_confusion_matrix"]
    confusions = worst_confusions(matrix, classes)
    if confusions:
        lines += ["", "Most common mistakes, true class then what the model said.", ""]
        lines += [f"- {t} taken for {p}, {times(n)}" for t, p, n in confusions]
    if calibration is None:
        lines += ["", "Not calibrated yet. The model does not ship without calibration."]
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "## Calibration and refusal",
        "",
        f"Temperature {calibration['temperature']:.3f}. Expected calibration error "
        f"{calibration['ece_before']:.3f} before and {calibration['ece_after']:.3f} after. "
        f"The reject cut is the lowest that refuses at least "
        f"{percent(calibration['min_unknown_rejected'])} of unknowns.",
        "",
        "Known accuracy counts a refused known item as wrong. Precision is the share of "
        "accepted answers that are right.",
        "",
        "| Cut | Threshold | Known accuracy | Known refused | Precision | Unknown refused |",
        "|---|---|---|---|---|---|",
        point_row("Reject, where chosen", calibration.get("chosen")),
        point_row("Plain speech, where chosen", calibration.get("high")),
    ]
    held = calibration.get("held_out")
    if held:
        lines += [
            point_row("Reject, held out", held.get("chosen")),
            point_row("Plain speech, held out", held.get("high")),
            "",
            f"Held out rows are {held['test_count']} test items and {held['unknown_count']} "
            "unknowns that played no part in choosing the cuts. These are the numbers to "
            "report.",
        ]
    return "\n".join(lines) + "\n"


def write(run: Path, out: Path, title: str) -> str:
    train = json.loads((run / "train_report.json").read_text(encoding="utf-8"))
    cal_path = run / "calibration.json"
    calibration = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else None
    text = render(train, calibration, title)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return text
