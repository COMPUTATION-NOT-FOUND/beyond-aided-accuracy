"""Near duplicate grouping and a group aware split. Backlog P4-12, D-040.

Taken from the sample currency notebook. Photos of one physical note, burst shots and
frames of one clip look almost the same. If one sits in train and its twin in val,
validation accuracy is inflated. So every image gets a difference hash, rows within a
small Hamming distance are chained into one group, rows that already share a group
stay together, and whole groups are dealt to splits per class.

numpy and a union find replace the notebook's scipy and scikit-learn.

Hashes miss the worst leak in phone photo sets. Shots of one note on one background,
taken seconds apart, differ enough in framing to pass the hash test, yet a model that
sees one of them in training has all but seen the others. When a file name carries its
capture time, IMG20211228103936 or IMG_20211228_103936, shots of one label taken within
`gap` seconds of the previous one form a session, and a session is one group.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from roshni_train.manifest import UNKNOWN, Manifest, Row
from roshni_train.metrics import denomination

HASH_SIZE = 16
DEFAULT_MAX_DISTANCE = 12
BLOCK = 512


def dhash(image: Image.Image, size: int = HASH_SIZE) -> np.ndarray:
    """Difference hash of size by size bits, set where a pixel is brighter than its left one."""
    grey = ImageOps.exif_transpose(image).convert("L")
    small = grey.resize((size + 1, size), Image.Resampling.BILINEAR)
    a = np.asarray(small, dtype=np.int16)
    bits: np.ndarray = (a[:, 1:] > a[:, :-1]).reshape(-1)
    return bits


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def near_duplicate_pairs(bits: np.ndarray, max_distance: int) -> list[tuple[int, int]]:
    """Index pairs i < j whose hashes differ in at most max_distance bits."""
    if len(bits) == 0:
        return []
    ones = bits.astype(np.float32)
    zeros = 1.0 - ones
    width = bits.shape[1]
    pairs: list[tuple[int, int]] = []
    for start in range(0, len(bits), BLOCK):
        agree = ones[start : start + BLOCK] @ ones.T + zeros[start : start + BLOCK] @ zeros.T
        ii, jj = np.where(width - agree <= max_distance)
        pairs.extend((int(i) + start, int(j)) for i, j in zip(ii, jj, strict=True) if i + start < j)
    return pairs


CAPTURE_TIME = re.compile(r"(20\d{6})[_-]?(\d{6})")
DEFAULT_SESSION_GAP = 120
SESSION = "session:"


def capture_time(path: str) -> datetime | None:
    match = CAPTURE_TIME.search(Path(path).stem)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def session_key(label: str) -> str:
    """The note value for note classes, so both sides shot together stay together."""
    value = denomination(label)
    return f"pkr_{value}" if value is not None else label


def group_sessions(manifest: Manifest, gap: int = DEFAULT_SESSION_GAP) -> Manifest:
    """Known rows of one label shot within `gap` seconds of each other share a group.

    For notes the label is the value, pkr_500, because the front and the back of one note
    are often shot together on one background, and splitting them would leak the value.

    Only rows whose group is empty, their own path or an earlier session, and whose name
    carries a capture time, are touched, so clip groups and crop groups stay as they are.
    """
    timed: dict[tuple[str, str], list[tuple[datetime, int]]] = defaultdict(list)
    for i, r in enumerate(manifest.rows):
        own_group = bool(r.group) and r.group != r.path and not r.group.startswith(SESSION)
        when = None if r.label == UNKNOWN or own_group else capture_time(r.path)
        if when is not None:
            timed[(r.source, session_key(r.label))].append((when, i))
    group_of: dict[int, str] = {}
    for (_, key), shots in timed.items():
        shots.sort()
        start = previous = shots[0][0]
        for when, i in shots:
            if (when - previous).total_seconds() > gap:
                start = when
            previous = when
            group_of[i] = f"{SESSION}{key}:{start:%Y%m%d%H%M%S}"
    return Manifest(
        tuple(
            replace(r, group=group_of[i]) if i in group_of else r
            for i, r in enumerate(manifest.rows)
        )
    )


def known_indices(manifest: Manifest) -> list[int]:
    """Rows that train or validate. Unknown rows always sit in the unknown split, so they
    never need grouping, and skipping them keeps a large public unknown set cheap."""
    return [i for i, r in enumerate(manifest.rows) if r.label != UNKNOWN]


def regroup(
    manifest: Manifest,
    bits: np.ndarray,
    max_distance: int = DEFAULT_MAX_DISTANCE,
    indices: list[int] | None = None,
) -> Manifest:
    """Chain near duplicates and rows that already share a group into one group.

    `bits` holds one hash per row named in `indices`, in that order, or one per manifest
    row when `indices` is None. A merged group takes the group key of its first row, so
    clip and photo names survive where they can. Known and unknown rows are never chained.
    """
    rows = manifest.rows
    at = list(range(len(rows))) if indices is None else indices
    uf = UnionFind(len(rows))
    # A known item and an unknown one never share a group, they sit in different splits.
    # Crops of one photo can be both, a cup and a hand, so the photo splits in two.
    first_of: dict[tuple[str, bool], int] = {}
    for i, r in enumerate(rows):
        uf.union(first_of.setdefault((r.group_key, r.label == UNKNOWN), i), i)
    for a, b in near_duplicate_pairs(bits, max_distance):
        i, j = at[a], at[b]
        if (rows[i].label == UNKNOWN) == (rows[j].label == UNKNOWN):
            uf.union(i, j)
    keys = [rows[uf.find(i)].group_key for i in range(len(rows))]
    known_keys = {k for k, r in zip(keys, rows, strict=True) if r.label != UNKNOWN}
    return Manifest(
        tuple(
            replace(r, group=f"{k}:unknown" if r.label == UNKNOWN and k in known_keys else k)
            for k, r in zip(keys, rows, strict=True)
        )
    )


PROGRESS_EVERY = 2000


def hash_rows(
    manifest: Manifest, root: Path, indices: list[int] | None = None, report: bool = False
) -> np.ndarray:
    """One hash per row in `indices`, or per row when None. JPEGs decode at reduced size."""
    chosen = range(len(manifest.rows)) if indices is None else indices
    bits = []
    for n, i in enumerate(chosen, start=1):
        with Image.open(root / manifest.rows[i].path) as image:
            image.draft("L", (HASH_SIZE * 4, HASH_SIZE * 4))
            bits.append(dhash(image))
        if report and n % PROGRESS_EVERY == 0:
            print(f"hashed {n} of {len(chosen)}", flush=True)
    return np.stack(bits) if bits else np.zeros((0, HASH_SIZE * HASH_SIZE), dtype=bool)


def assign_splits(
    manifest: Manifest, val_fraction: float = 0.15, test_fraction: float = 0.0, seed: int = 0
) -> Manifest:
    """Deal whole groups to train, val and test, class by class.

    A group belongs to the class of its first row. Unknown rows keep the unknown split.
    Every class with two or more groups gets at least one in val and one in train. A
    class with one group goes to train, and validate will say it has no val images.
    """
    rng = random.Random(seed)
    groups_of: dict[str, list[str]] = defaultdict(list)
    size: dict[str, int] = defaultdict(int)
    for r in manifest.rows:
        if r.label == UNKNOWN:
            continue
        if r.group_key not in size:
            groups_of[r.label].append(r.group_key)
        size[r.group_key] += 1

    split_of: dict[str, str] = {}
    for label in sorted(groups_of):
        groups = sorted(groups_of[label])
        rng.shuffle(groups)
        total = sum(size[g] for g in groups)
        for target, fraction in (("val", val_fraction), ("test", test_fraction)):
            wanted = fraction * total
            taken = 0
            # The first group always goes, later ones only if they do not overshoot the share.
            while (
                len(groups) > 1
                and fraction > 0
                and (taken == 0 or taken + size[groups[-1]] <= wanted)
            ):
                g = groups.pop()
                split_of[g] = target
                taken += size[g]
        for g in groups:
            split_of[g] = "train"

    def split_for(r: Row) -> str:
        return UNKNOWN if r.label == UNKNOWN else split_of[r.group_key]

    return Manifest(tuple(replace(r, split=split_for(r)) for r in manifest.rows))
