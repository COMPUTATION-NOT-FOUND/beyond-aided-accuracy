"""D-075. Stills from plain phone video: blur and duplicate choice, frames.csv, sheets."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from roshni_train.video import (
    BLURRED,
    CALIBRATE,
    DUPLICATE,
    KEPT,
    TEST,
    TRAIN,
    Sampled,
    choose,
    contact_sheet,
    sample,
    time_blocks,
    write_rows,
)

cv2 = pytest.importorskip("cv2")

ZERO = np.zeros(256, dtype=bool)
ONES = np.ones(256, dtype=bool)


def test_a_frame_far_below_the_median_is_blurred() -> None:
    status = choose([100.0, 5.0, 100.0], [ZERO, ONES, ONES], 0.4, 10)
    assert status == [KEPT, BLURRED, KEPT]


def test_a_twin_of_the_last_kept_frame_is_dropped() -> None:
    assert choose([100.0, 100.0], [ZERO, ZERO], 0.4, 10) == [KEPT, DUPLICATE]


def test_a_blurred_frame_does_not_block_its_sharp_twin() -> None:
    status = choose([100.0, 5.0, 100.0, 100.0], [ZERO, ONES, ONES, ONES], 0.4, 10)
    assert status == [KEPT, BLURRED, KEPT, DUPLICATE]


def test_no_frames_is_no_rows() -> None:
    assert choose([], [], 0.4, 10) == []


def _clip(path: Path, seconds: int = 3, fps: int = 10) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (128, 96))
    random = np.random.default_rng(0)
    for _ in range(seconds):
        noise = random.integers(0, 255, (12, 16, 3), dtype=np.uint8)
        frame = cv2.resize(noise, (128, 96), interpolation=cv2.INTER_NEAREST)
        for _ in range(fps):
            writer.write(frame)
    writer.release()


def test_sample_writes_only_kept_frames(tmp_path: Path) -> None:
    clip = tmp_path / "walk.mp4"
    _clip(clip)
    rows = sample(clip, tmp_path / "out", rate=2.0)
    assert [r.index for r in rows] == list(range(len(rows)))
    assert rows[1].second == pytest.approx(0.5, abs=0.11)
    written = {p.name for p in (tmp_path / "out" / "walk").iterdir()}
    assert written == {r.name for r in rows if r.status == KEPT}
    assert len(written) >= 2


def test_rows_and_sheet(tmp_path: Path) -> None:
    rows = [Sampled("walk", 3, 1.5, 88.0, KEPT)]
    write_rows(rows, tmp_path / "frames.csv")
    text = (tmp_path / "frames.csv").read_text(encoding="utf-8")
    assert "walk,3,1.5,88.0,kept,walk_0003.jpg" in text
    image = tmp_path / "walk_0003.jpg"
    Image.new("RGB", (400, 300), "white").save(image)
    contact_sheet([image] * 3, tmp_path / "sheet.jpg", columns=2, thumb=100)
    with Image.open(tmp_path / "sheet.jpg") as sheet:
        assert sheet.size == (200, 200)


def _rows(n: int) -> list[Sampled]:
    return [Sampled("walk", i, i * 0.5, 50.0, KEPT) for i in range(n)]


def test_time_blocks_run_in_order_with_a_gap_after_each_cut() -> None:
    splits = time_blocks(_rows(20), set())
    names = [f"walk_{i:04d}.jpg" for i in range(20)]
    assert [splits.get(n) for n in names[:12]] == ["train"] * 12
    assert names[12] not in splits and names[13] not in splits
    assert splits[names[14]] == "calibrate"
    assert names[16] not in splits and names[17] not in splits
    assert splits[names[18]] == "test"


def test_excluded_and_dropped_frames_get_no_split() -> None:
    rows = [*_rows(20), Sampled("walk", 20, 10.0, 1.0, BLURRED)]
    splits = time_blocks(rows, {"walk_0003.jpg"})
    assert "walk_0003.jpg" not in splits
    assert "walk_0020.jpg" not in splits


def test_time_blocks_follow_the_order_given() -> None:
    blocks = ((TEST, 0.2), (TRAIN, 0.6), (CALIBRATE, 0.2))
    splits = time_blocks(_rows(20), set(), blocks)
    order = [splits[n] for n in sorted(splits)]
    assert order[0] == TEST
    assert order[-1] == CALIBRATE
    assert order.index(TRAIN) > order.index(TEST)
