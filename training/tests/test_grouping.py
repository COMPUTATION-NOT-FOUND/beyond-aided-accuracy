"""Backlog P4-12, D-040. Registry T-026. Near duplicate grouping and the group split."""

from pathlib import Path

import numpy as np
from PIL import Image

from roshni_train.grouping import (
    assign_splits,
    dhash,
    hash_rows,
    near_duplicate_pairs,
    regroup,
)
from roshni_train.manifest import Manifest, Row, validate


def stripes(phase: int, size: int = 64) -> Image.Image:
    x = np.arange(size)
    row = ((x + phase) // 8 % 2 * 255).astype(np.uint8)
    return Image.fromarray(np.tile(row, (size, 1))).convert("RGB")


def gradient(direction: int, size: int = 64) -> Image.Image:
    x = np.linspace(0, 255, size).astype(np.uint8)
    a = np.tile(x if direction > 0 else x[::-1], (size, 1))
    return Image.fromarray(a).convert("RGB")


def test_hash_is_size_squared_bits() -> None:
    assert dhash(stripes(0)).shape == (256,)


def test_identical_and_slightly_brighter_images_pair_up() -> None:
    a = gradient(1)
    b = Image.eval(a, lambda v: min(255, v + 10))
    bits = np.stack([dhash(a), dhash(b)])
    assert near_duplicate_pairs(bits, 12) == [(0, 1)]


def test_different_images_do_not_pair() -> None:
    bits = np.stack([dhash(gradient(1)), dhash(gradient(-1))])
    assert near_duplicate_pairs(bits, 12) == []


def test_empty_input_has_no_pairs() -> None:
    assert near_duplicate_pairs(np.zeros((0, 256), dtype=bool), 12) == []


def row(path: str, label: str = "pkr_500", group: str = "") -> Row:
    return Row(path, label, "normal", "train", False, group=group)


def test_regroup_chains_hashes_and_existing_groups() -> None:
    m = Manifest(
        (row("a.jpg"), row("b.jpg"), row("c.jpg", group="clip"), row("d.jpg", group="clip"))
    )
    bits = np.stack([dhash(gradient(1)), dhash(gradient(1)), dhash(stripes(0)), dhash(stripes(4))])
    groups = [r.group for r in regroup(m, bits).rows]
    assert groups[0] == groups[1] == "a.jpg"
    assert groups[2] == groups[3] == "clip"
    assert groups[0] != groups[2]


def many(label: str, n_groups: int, per_group: int) -> list[Row]:
    return [
        row(f"{label}/{g}/{i}.jpg", label, group=f"{label}-{g}")
        for g in range(n_groups)
        for i in range(per_group)
    ]


def test_split_keeps_groups_whole_and_reaches_val() -> None:
    m = Manifest(
        tuple(
            many("pkr_500", 10, 5)
            + many("pkr_1000", 6, 5)
            + [Row("u.jpg", "unknown", "normal", "unknown", False)]
        )
    )
    out = assign_splits(m, val_fraction=0.2, seed=3)
    validate(out, min_per_class=5)
    for label in ("pkr_500", "pkr_1000"):
        splits = {r.split for r in out.rows if r.label == label}
        assert splits == {"train", "val"}
    assert out.rows[-1].split == "unknown"


def test_split_is_repeatable() -> None:
    m = Manifest(tuple(many("pkr_500", 10, 2)))
    assert assign_splits(m, seed=1) == assign_splits(m, seed=1)


def test_test_split_when_asked() -> None:
    m = Manifest(tuple(many("pkr_500", 10, 2)))
    splits = {r.split for r in assign_splits(m, val_fraction=0.2, test_fraction=0.2).rows}
    assert splits == {"train", "val", "test"}


def test_single_group_stays_in_train() -> None:
    m = Manifest(tuple(many("pkr_500", 1, 4)))
    assert {r.split for r in assign_splits(m).rows} == {"train"}


def test_hash_rows_reads_files(tmp_path: Path) -> None:
    gradient(1).save(tmp_path / "a.png")
    bits = hash_rows(Manifest((row("a.png"),)), tmp_path)
    assert bits.shape == (1, 256)


def test_known_and_unknown_never_share_a_group() -> None:
    known = row("k.jpg")
    unknown = Row("u.jpg", "unknown", "normal", "unknown", False)
    bits = np.stack([dhash(gradient(1)), dhash(gradient(1))])
    out = regroup(Manifest((known, unknown)), bits)
    assert out.rows[0].group != out.rows[1].group


def test_one_clip_in_three_goes_to_val() -> None:
    m = Manifest(tuple(many("pkr_500", 3, 8)))
    out = assign_splits(m, val_fraction=0.34)
    assert [r.split for r in out.rows].count("val") == 8


def test_only_known_rows_are_hashed(tmp_path: Path) -> None:
    from roshni_train.grouping import known_indices

    gradient(1).save(tmp_path / "a.png")
    gradient(1).save(tmp_path / "b.png")
    rows = (
        row("a.png"),
        Row("missing.png", "unknown", "normal", "unknown", False),
        row("b.png"),
    )
    m = Manifest(rows)
    known = known_indices(m)
    assert known == [0, 2]
    bits = hash_rows(m, tmp_path, known)
    out = regroup(m, bits, indices=known)
    assert out.rows[0].group == out.rows[2].group == "a.png"
    assert out.rows[1].group == "missing.png"


def test_capture_time_from_phone_names() -> None:
    from roshni_train.grouping import capture_time

    assert capture_time("a/IMG20211228103936.jpg") is not None
    assert capture_time("a/IMG_20211228_103936.jpg") == capture_time("a/IMG20211228103936.jpg")
    assert capture_time("a/photo1.jpg") is None
    assert capture_time("a/IMG20211399103936.jpg") is None


def test_sessions_group_shots_seconds_apart_both_sides_together() -> None:
    from roshni_train.grouping import group_sessions

    def shot(name: str, label: str = "pkr_500_front", group: str = "") -> Row:
        return Row(f"x/{name}.jpg", label, "normal", "train", False, group=group or f"x/{name}.jpg")

    rows = (
        shot("IMG20211228103936"),
        shot("IMG20211228104036"),
        shot("IMG20211228110000"),
        shot("IMG20211228103950", label="pkr_500_back"),
        shot("IMG20211228103940", group="clip7"),
        shot("photo"),
    )
    out = group_sessions(Manifest(rows)).rows
    assert out[0].group == out[1].group == out[3].group == "session:pkr_500:20211228103936"
    assert out[2].group == "session:pkr_500:20211228110000"
    assert out[4].group == "clip7"
    assert out[5].group == "x/photo.jpg"


def test_sessions_are_recomputed_on_a_rerun() -> None:
    from roshni_train.grouping import group_sessions

    old = Row(
        "x/IMG20211228103936.jpg", "pkr_500_back", "normal", "train", False, group="session:old"
    )
    assert group_sessions(Manifest((old,))).rows[0].group == "session:pkr_500:20211228103936"


def test_photo_with_known_and_unknown_crops_splits_in_two() -> None:
    from roshni_train.manifest import validate

    cup = [Row(f"c{i}.jpg", "cup", "normal", "train", False, group="ds:photo") for i in range(3)]
    hand = Row("h.jpg", "unknown", "normal", "unknown", False, group="ds:photo")
    other = [Row(f"o{i}.jpg", "cup", "normal", "val", False, group=f"ds:o{i}") for i in range(2)]
    bits = np.zeros((0, 256), dtype=bool)
    out = regroup(Manifest((*cup, hand, *other)), bits, indices=[])
    assert {r.group for r in out.rows[:3]} == {"ds:photo"}
    assert out.rows[3].group == "ds:photo:unknown"
    validate(out, min_per_class=1)
