"""Public datasets to manifest rows. Backlog P4-08 and P4-12, D-035, D-039.

Public sets are not copied. The manifest stores paths relative to the dataset root, so
the public folders must sit under it, for example D:/RoshniData/public/<set>. Rows come
in with condition normal, the set's name as source, split train, and the path as group.
`manifest group` then chains near copies and deals the splits, D-040.

Folder layout, one folder per class. Two ways to name the class.

    plain      the folder name, lower case, spaces and dashes to underscores
    currency   folders like 500_front become pkr_500_front, others are skipped

Labels named in a holdout list become unknown rows, so a public set supplies its own
open set test, D-039. With `all_unknown` a whole set becomes unknown rows, so household
photos can teach the note model what is not a note.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from roshni_train.manifest import UNKNOWN, Manifest, Row

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CURRENCY_FOLDER = re.compile(r"^(\d+)[ _-]?(front|back)$", re.IGNORECASE)


class IntakeError(ValueError):
    """The public folder cannot be taken in. The message says why."""


def plain_label(folder: str) -> str | None:
    label = re.sub(r"[^a-z0-9]+", "_", folder.lower()).strip("_")
    return label or None


def currency_label(folder: str) -> str | None:
    match = CURRENCY_FOLDER.match(folder.strip())
    if match is None:
        return None
    return f"pkr_{int(match.group(1))}_{match.group(2).lower()}"


NAMERS = {"plain": plain_label, "currency": currency_label}


@dataclass
class IntakeResult:
    manifest: Manifest
    added: dict[str, int] = field(default_factory=dict)
    skipped_folders: list[str] = field(default_factory=list)


def images_under(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def folders(
    source_dir: Path,
    root: Path,
    source: str,
    existing: Manifest,
    naming: str = "plain",
    holdout: frozenset[str] = frozenset(),
    all_unknown: bool = False,
) -> IntakeResult:
    """One row per image in each class folder of `source_dir`. Paths already listed are kept."""
    namer = NAMERS[naming]
    try:
        source_dir.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise IntakeError(f"{source_dir} must sit under the dataset root {root}") from error
    known_paths = {r.path for r in existing.rows}
    rows = list(existing.rows)
    result = IntakeResult(Manifest(()))
    for folder in sorted(p for p in source_dir.iterdir() if p.is_dir()):
        label = namer(folder.name)
        if label is None:
            result.skipped_folders.append(folder.name)
            continue
        is_holdout = all_unknown or label in holdout
        for image in images_under(folder):
            path = image.resolve().relative_to(root.resolve()).as_posix()
            if path in known_paths:
                continue
            rows.append(
                Row(
                    path,
                    UNKNOWN if is_holdout else label,
                    "normal",
                    UNKNOWN if is_holdout else "train",
                    False,
                    source,
                    path,
                )
            )
            key = UNKNOWN if is_holdout else label
            result.added[key] = result.added.get(key, 0) + 1
    result.manifest = Manifest(tuple(rows))
    return result


def read_holdout(path: Path | None) -> frozenset[str]:
    """One label per line. Blank lines and lines starting with # are ignored."""
    if path is None:
        return frozenset()
    lines = path.read_text(encoding="utf-8").splitlines()
    return frozenset(s.strip() for s in lines if s.strip() and not s.startswith("#"))
