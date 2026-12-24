"""Urdu names for a model's classes. Backlog P4-01, D-034.

Names are looked up, never recognised. This drafts the names CSV that export folds into
the metadata. Rows already in the CSV are kept as they are, so a signed off name is never
overwritten. New classes take a draft from training/tables/urdu_dictionary.csv, matched on
the exact class id or its simple plural, and are left blank when nothing matches. The app
never speaks a class with a blank name.

Every draft needs native speaker sign off before the pilot. The signed_off column stays
empty until a speaker fills it, and the report counts the rows still waiting.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

FIELDS = ["id", "urdu", "transliteration", "signed_off"]


@dataclass(frozen=True)
class Name:
    id: str
    urdu: str
    transliteration: str
    signed_off: str = ""


def read_csv(path: Path) -> dict[str, Name]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {
            r["id"]: Name(r["id"], r["urdu"], r["transliteration"], r.get("signed_off") or "")
            for r in csv.DictReader(f)
        }


def write_csv(names: list[Name], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for n in names:
            writer.writerow([n.id, n.urdu, n.transliteration, n.signed_off])


def lookup(class_id: str, dictionary: dict[str, Name]) -> Name | None:
    for key in (class_id, class_id.removesuffix("s"), f"{class_id}s"):
        if key in dictionary:
            found = dictionary[key]
            return Name(class_id, found.urdu, found.transliteration)
    return None


def draft(
    classes: list[str], dictionary: dict[str, Name], existing: dict[str, Name]
) -> tuple[list[Name], list[str]]:
    """Names for every class, in class order, and the classes left without one."""
    out: list[Name] = []
    missing: list[str] = []
    for c in classes:
        name = existing.get(c) or lookup(c, dictionary) or Name(c, "", "")
        if not name.urdu:
            missing.append(c)
        out.append(name)
    return out, missing
