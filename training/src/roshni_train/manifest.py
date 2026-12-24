"""Dataset manifest. Backlog P3-01 and P3-04.

One CSV row per image, kept next to the images outside the repository. The manifest is
the only thing the pipeline reads, so its rules are the dataset's rules. Unknown items
never train. Images the team collected that are flagged as containing a person are
rejected outright, because the collection protocol says to discard them. Public sets
may contain people, D-038, so the rule follows the `source` column.

Two optional columns arrived on 2026-10-02. `source` says where a row came from, `own`
for the team's clips and photos, otherwise the public set's name. `group` ties rows that
must stay in one split, the frames of one clip or the crops of one photo, D-036 and
D-040. A manifest without them reads as before, every row its own group from `own`.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

UNKNOWN = "unknown"
OWN = "own"
SPLITS = ("train", "val", "test", "unknown")
CONDITIONS = ("normal", "dark", "blur", "glare", "partial", "folded", "worn")


@dataclass(frozen=True)
class Row:
    """One image. `label` is a class id or `unknown`. `condition` is how it was shot."""

    path: str
    label: str
    condition: str
    split: str
    contains_person: bool
    source: str = OWN
    group: str = ""

    @property
    def group_key(self) -> str:
        """The group this row belongs to. A row without one is its own group."""
        return self.group or self.path


@dataclass(frozen=True)
class Manifest:
    rows: tuple[Row, ...]

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(sorted({r.label for r in self.rows if r.label != UNKNOWN}))

    def split(self, name: str) -> tuple[Row, ...]:
        return tuple(r for r in self.rows if r.split == name)

    def digest(self) -> str:
        """Stable hash of the manifest content, written into every training report.

        Source and group join the hash only when set, so manifests written before they
        existed keep the digest their reports recorded.
        """
        h = hashlib.sha256()
        for r in self.rows:
            line = f"{r.path}|{r.label}|{r.condition}|{r.split}|{r.contains_person}"
            if r.source != OWN or r.group:
                line += f"|{r.source}|{r.group}"
            h.update(f"{line}\n".encode())
        return h.hexdigest()[:16]


class ManifestError(ValueError):
    """The manifest breaks a dataset rule. The message says which."""


FIELDS = ["path", "label", "condition", "split", "contains_person", "source", "group"]


def read(path: Path) -> Manifest:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = tuple(
            Row(
                path=r["path"],
                label=r["label"],
                condition=r["condition"],
                split=r["split"],
                contains_person=r.get("contains_person", "false").strip().lower() == "true",
                source=(r.get("source") or OWN).strip(),
                group=(r.get("group") or "").strip(),
            )
            for r in reader
        )
    return Manifest(rows)


def write(manifest: Manifest, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for r in manifest.rows:
            person = str(r.contains_person).lower()
            writer.writerow([r.path, r.label, r.condition, r.split, person, r.source, r.group])


def validate(manifest: Manifest, min_per_class: int = 20, check_files: Path | None = None) -> None:
    """Raise ManifestError on the first broken rule. Rules, in order.

    1. No row the team collected may be flagged as containing a person.
    2. Every split and condition must be a known value.
    3. Unknown labelled rows live only in the unknown split, and that split holds only them.
    4. Every class appears in train and in val.
    5. Every class has at least `min_per_class` training images.
    6. No path appears twice.
    7. No group spans two splits, so near copies never sit in train and val at once.
    8. If `check_files` is given, every path exists under it.
    """
    people = [r.path for r in manifest.rows if r.contains_person and r.source == OWN]
    if people:
        raise ManifestError(
            f"{len(people)} rows contain a person and must be discarded, first: {people[0]}"
        )

    for r in manifest.rows:
        if r.split not in SPLITS:
            raise ManifestError(f"unknown split {r.split!r} for {r.path}")
        if r.condition not in CONDITIONS:
            raise ManifestError(f"unknown condition {r.condition!r} for {r.path}")

    for r in manifest.rows:
        if r.label == UNKNOWN and r.split != UNKNOWN:
            raise ManifestError(
                f"unknown item {r.path} is in split {r.split}, it may only be in the unknown split"
            )
        if r.label != UNKNOWN and r.split == UNKNOWN:
            raise ManifestError(f"known item {r.path} labelled {r.label} is in the unknown split")

    train_counts = Counter(r.label for r in manifest.split("train"))
    val_classes = {r.label for r in manifest.split("val")}
    for label in manifest.classes:
        if label not in train_counts:
            raise ManifestError(f"class {label} has no training images")
        if label not in val_classes:
            raise ManifestError(f"class {label} has no validation images")
        if train_counts[label] < min_per_class:
            raise ManifestError(
                f"class {label} has {train_counts[label]} training images, needs {min_per_class}"
            )

    duplicates = [p for p, n in Counter(r.path for r in manifest.rows).items() if n > 1]
    if duplicates:
        raise ManifestError(f"path listed twice: {duplicates[0]}")

    split_of: dict[str, str] = {}
    for r in manifest.rows:
        seen = split_of.setdefault(r.group_key, r.split)
        if seen != r.split:
            raise ManifestError(f"group {r.group_key} is in both {seen} and {r.split}")

    if check_files is not None:
        for r in manifest.rows:
            if not (check_files / r.path).is_file():
                raise ManifestError(f"missing file {r.path}")


def summary(manifest: Manifest) -> dict[str, dict[str, int]]:
    """Counts per split, condition, label and source, for the training report."""
    return {
        "split": dict(Counter(r.split for r in manifest.rows)),
        "condition": dict(Counter(r.condition for r in manifest.rows)),
        "label": dict(Counter(r.label for r in manifest.rows)),
        "source": dict(Counter(r.source for r in manifest.rows)),
    }


def prune(manifest: Manifest, min_per_class: int) -> tuple[Manifest, list[str]]:
    """Classes with fewer than `min_per_class` training rows become unknown rows.

    Too few examples to learn from, but still real things the model should refuse, so
    they move to the unknown split instead of being dropped. Returns the pruned labels.
    """
    train_counts = Counter(r.label for r in manifest.split("train"))
    rare = sorted(c for c in manifest.classes if train_counts[c] < min_per_class)
    rows = tuple(
        Row(r.path, UNKNOWN, r.condition, UNKNOWN, r.contains_person, r.source, r.group)
        if r.label in rare
        else r
        for r in manifest.rows
    )
    return Manifest(rows), rare
