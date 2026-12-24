"""Backlog P4-07, D-036. Registry T-027. Clip names, frame sampling, manifest rows."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from roshni_train.frames import ClipNameError, extract, parse_name, resize_long_side
from roshni_train.manifest import Manifest

cv2 = pytest.importorskip("cv2")


@pytest.mark.parametrize(
    ("name", "label", "condition"),
    [
        ("pkr_5000_front_worn_01.mp4", "pkr_5000_front", "worn"),
        ("pkr_5000_back_dirty_02.mp4", "pkr_5000_back", "worn"),
        ("olpers_milk_1l_lowlight_03.mov", "olpers_milk_1l", "dark"),
        ("shan_biryani_front_02.mp4", "shan_biryani_front", "normal"),
        ("unknown_receipt_01.mp4", "unknown", "normal"),
        ("unknown_fake_5000_folded_01.mp4", "unknown", "folded"),
        ("PKR_500_Front_Clean_01.MP4", "pkr_500_front", "normal"),
    ],
)
def test_names(name: str, label: str, condition: str) -> None:
    parsed = parse_name(Path(name))
    assert (parsed.label, parsed.condition) == (label, condition)


@pytest.mark.parametrize(
    "name", ["pkr 500 front 01.mp4", "pkr_500_front.mp4", "01.mp4", "a-b_01.mp4"]
)
def test_bad_names_stop_with_the_file_name(name: str) -> None:
    with pytest.raises(ClipNameError, match=name.split(".")[0]):
        parse_name(Path(name))


def test_long_side_shrinks_only() -> None:
    assert resize_long_side(Image.new("RGB", (1920, 1080))).size == (640, 360)
    assert resize_long_side(Image.new("RGB", (320, 240))).size == (320, 240)


def write_clip(path: Path, seconds: float, fps: int = 10, value: int = 120) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (96, 64))
    for i in range(int(seconds * fps)):
        frame = np.full((64, 96, 3), (value + i) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_extract_two_frames_a_second_and_skip_on_rerun(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    clips.mkdir()
    root = tmp_path / "data"
    write_clip(clips / "pkr_500_front_clean_01.mp4", 3)
    write_clip(clips / "unknown_receipt_01.mp4", 1)
    manifest, log = extract(clips, root, Manifest(()))
    note = [r for r in manifest.rows if r.label == "pkr_500_front"]
    unknown = [r for r in manifest.rows if r.label == "unknown"]
    assert len(note) == 6
    assert len(unknown) == 2
    assert {r.group for r in note} == {"pkr_500_front_clean_01"}
    assert {r.split for r in unknown} == {"unknown"}
    assert all((root / r.path).is_file() for r in manifest.rows)
    again, log = extract(clips, root, manifest)
    assert again == manifest
    assert all("skipped" in line for line in log)


def test_bad_name_stops_before_any_frame_is_written(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    clips.mkdir()
    write_clip(clips / "pkr_500_front_01.mp4", 1)
    write_clip(clips / "bad name.mp4", 1)
    with pytest.raises(ClipNameError, match="bad name"):
        extract(clips, tmp_path / "data", Manifest(()))
    assert not (tmp_path / "data").exists()


def test_cli_frames_writes_a_valid_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from roshni_train.cli import main
    from roshni_train.manifest import read, validate

    clips = tmp_path / "clips"
    clips.mkdir()
    for n in range(3):
        write_clip(clips / f"pkr_500_front_clean_0{n}.mp4", 2, value=40 * n)
    root = tmp_path / "data"
    assert main(["frames", str(clips), "--root", str(root)]) == 0
    m = read(root / "manifest.csv")
    validate(m, min_per_class=2, check_files=root)
    assert {r.split for r in m.rows} == {"train", "val"}
    out = capsys.readouterr().out
    assert "12 rows" in out
    assert "warning" not in out


def test_cli_frames_warns_below_three_clips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from roshni_train.cli import main

    clips = tmp_path / "clips"
    clips.mkdir()
    write_clip(clips / "pkr_500_front_clean_01.mp4", 1)
    assert main(["frames", str(clips), "--root", str(tmp_path / "data")]) == 0
    assert "warning: pkr_500_front has 1 clips, film at least three" in capsys.readouterr().out
