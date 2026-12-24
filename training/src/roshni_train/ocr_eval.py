"""Scores an OCR engine on COCO-Text, plan of 2026-10-26.

COCO-Text v2 marks every text region on COCO train2014 photos, which are also COCO 2017
train photos, CC BY 4.0 annotations. The test set is a seeded sample of its val split,
photos with at least one legible machine printed English word at least MIN_HEIGHT pixels
tall, which is about what a phone at arm's length makes of a label.

    recall     words in the answer key found in the engine's words, each matched once
    precision  engine words that match any word written on the photo, legible or not

Words are compared lower case with punctuation stripped, and words shorter than two
characters are ignored on both sides. The sample is written to a list so the app's ML Kit
can be scored on exactly the same photos.
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MIN_HEIGHT = 12
NOT_WORD = re.compile(r"[^0-9a-z]+")


def norm(word: str) -> str:
    return NOT_WORD.sub("", word.lower())


def words(texts: list[str]) -> list[str]:
    """Normalised words of two characters or more."""
    return [w for t in texts for w in (norm(x) for x in t.split()) if len(w) >= 2]


@dataclass(frozen=True)
class Item:
    file: str
    key: tuple[str, ...]
    written: tuple[str, ...]


def build_set(cocotext: Path, count: int, seed: int = 0) -> list[Item]:
    """The seeded test sample from COCO-Text val."""
    data = json.loads(cocotext.read_text(encoding="utf-8"))
    by_image: dict[int, list[dict[str, object]]] = {}
    for ann in data["anns"].values():
        by_image.setdefault(int(ann["image_id"]), []).append(ann)
    items = []
    for image_id, info in sorted(data["imgs"].items(), key=lambda kv: int(kv[0])):
        if info["set"] != "val":
            continue
        anns = by_image.get(int(image_id), [])
        key = [
            str(a["utf8_string"])
            for a in anns
            if a["legibility"] == "legible"
            and a["class"] == "machine printed"
            and a["language"] == "english"
            and float(a["bbox"][3]) >= MIN_HEIGHT  # type: ignore[index]
        ]
        if not words(key):
            continue
        written = [str(a.get("utf8_string", "")) for a in anns]
        items.append(Item(f"{int(image_id):012d}.jpg", tuple(words(key)), tuple(words(written))))
    random.Random(seed).shuffle(items)
    return items[:count]


def score(found: list[str], item: Item) -> tuple[int, int, int, int]:
    """Matched key words, key words, matched found words, found words."""
    got = Counter(words(found))
    key = Counter(item.key)
    matched_key = sum(min(n, got[w]) for w, n in key.items())
    written = set(item.written)
    matched_found = sum(n for w, n in got.items() if w in written)
    return matched_key, sum(key.values()), matched_found, sum(got.values())


def summarise(rows: list[tuple[int, int, int, int]], millis: list[float]) -> dict[str, float]:
    mk, k, mf, f = (sum(r[i] for r in rows) for i in range(4))
    recall = mk / k if k else 0.0
    precision = mf / f if f else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {
        "images": float(len(rows)),
        "key_words": float(k),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "median_ms": statistics.median(millis) if millis else 0.0,
        "p90_ms": sorted(millis)[int(0.9 * (len(millis) - 1))] if millis else 0.0,
    }


def write_set(items: list[Item], path: Path) -> None:
    path.write_text(
        json.dumps([{"file": i.file, "key": i.key, "written": i.written} for i in items], indent=1),
        encoding="utf-8",
    )


def read_set(path: Path) -> list[Item]:
    return [
        Item(r["file"], tuple(r["key"]), tuple(r["written"]))
        for r in json.loads(path.read_text(encoding="utf-8"))
    ]
