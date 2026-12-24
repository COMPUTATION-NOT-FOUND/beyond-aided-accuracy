"""Extra public sets added to a manifest without disturbing it. D-066.

The base manifest's rows, splits and unknowns stay exactly as they are, so a model
trained on the extended manifest is measured on the same test split and the same
unknowns as the one before it. Extra rows must already be grouped and dealt to splits
on their own, with `manifest group`. Their labels pass through a from,to table and must
land on a class the base already has. Unknown and skipped rows are dropped, so the
reject threshold is still set on the base's unknowns alone. Each source is capped per
class by whole groups, so one large set cannot drown the photos from real homes.
"""

from __future__ import annotations

import random
from collections import defaultdict

from roshni_train.boxes import SKIP
from roshni_train.intake import IntakeError
from roshni_train.manifest import UNKNOWN, Manifest, Row


def extend(
    base: Manifest,
    extra: Manifest,
    relabel: dict[str, str] | None = None,
    cap: int = 0,
    seed: int = 0,
) -> tuple[Manifest, dict[str, int]]:
    """Base rows, then the extra rows that fit, capped. Returns rows and counts per label."""
    table = relabel or {}
    allowed = {r.label for r in base.rows} - {UNKNOWN}
    known_paths = {r.path for r in base.rows}
    kept: list[Row] = []
    strange: set[str] = set()
    for r in extra.rows:
        label = table.get(r.label, r.label)
        if label in (SKIP, UNKNOWN) or r.split == UNKNOWN or r.path in known_paths:
            continue
        if label not in allowed:
            strange.add(r.label)
            continue
        kept.append(Row(r.path, label, r.condition, r.split, r.contains_person, r.source, r.group))
    if strange:
        raise IntakeError(f"labels with no class in the base, map or skip them: {sorted(strange)}")
    if cap > 0:
        kept = _cap(kept, cap, seed)
    counts: dict[str, int] = defaultdict(int)
    for r in kept:
        counts[r.label] += 1
    return Manifest((*base.rows, *kept)), dict(counts)


def _cap(rows: list[Row], cap: int, seed: int) -> list[Row]:
    """Whole groups in a seeded order until each source and label reaches the cap."""
    groups: dict[tuple[str, str], dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r.source, r.label)][r.group_key].append(r)
    rng = random.Random(seed)
    out: list[Row] = []
    for key in sorted(groups):
        names = sorted(groups[key])
        rng.shuffle(names)
        taken = 0
        for name in names:
            if taken >= cap:
                break
            out.extend(groups[key][name])
            taken += len(groups[key][name])
    return out
