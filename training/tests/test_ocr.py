"""The PP-OCRv6 reference pipeline's pure parts, plan of 2026-10-26."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roshni_train import ocr


def test_one_region_becomes_one_box_grown_by_the_unclip_distance() -> None:
    prob = np.zeros((64, 128), dtype=np.float32)
    prob[20:30, 10:70] = 0.9
    boxes = ocr.db_boxes(prob, 2.0, 2.0)
    assert len(boxes) == 1
    d = 60 * 10 * ocr.DB_UNCLIP / (2 * 70)
    (x0, y0), (x1, _), (_, y1), _ = boxes[0].corners
    assert x0 == pytest.approx((10 - d) * 2)
    assert y0 == pytest.approx((20 - d) * 2)
    assert x1 == pytest.approx((70 + d) * 2)
    assert y1 == pytest.approx((30 + d) * 2)
    assert boxes[0].score == pytest.approx(0.9)


def test_faint_tiny_and_empty_regions_are_dropped() -> None:
    prob = np.zeros((64, 64), dtype=np.float32)
    prob[5:15, 5:40] = 0.35
    prob[30:32, 5:40] = 0.95
    assert ocr.db_boxes(prob, 1.0, 1.0) == []


def test_rotated_box_follows_a_slanted_line() -> None:
    import cv2

    prob = np.zeros((100, 100), dtype=np.float32)
    cv2.line(prob, (10, 20), (80, 60), 0.9, thickness=6)
    box = ocr.db_boxes(prob, 1.0, 1.0, rotated=True)[0]
    (x0, y0), (x1, y1), _, _ = box.corners
    assert y1 > y0 + 20 and x1 > x0 + 40


def test_ctc_collapses_repeats_and_drops_blanks() -> None:
    chars = ["", "a", "b", "c"]
    seq = np.zeros((1, 6, 4), dtype=np.float32)
    for t, i in enumerate([1, 1, 0, 1, 2, 0]):
        seq[0, t, i] = 0.8
    text, conf = ocr.ctc_decode(seq, chars)[0]
    assert text == "aab"
    assert conf == pytest.approx(0.8)


def test_rec_input_keeps_aspect_and_pads_right() -> None:
    wide = np.full((24, 240, 3), 255, dtype=np.uint8)
    small = np.zeros((48, 48, 3), dtype=np.uint8)
    batch = ocr.rec_input([wide, small])
    assert batch.shape == (2, 3, 48, 480)
    assert batch[0, :, :, :480].min() == pytest.approx(1.0)
    assert batch[1, :, :, :48].max() == pytest.approx(-1.0)
    assert batch[1, :, :, 48:].max() == 0


def test_characters_add_blank_and_space_to_match_the_model(tmp_path: Path) -> None:
    yml = tmp_path / "inference.yml"
    yml.write_text("PostProcess:\n  character_dict:\n  - a\n  - b\n", encoding="utf-8")
    assert ocr.characters_from(yml, 4) == ["", "a", "b", " "]
    assert ocr.characters_from(yml, 3) == ["", "a", "b"]
    with pytest.raises(ValueError):
        ocr.characters_from(yml, 9)


def test_ascii_head_keeps_blank_and_printable_ascii_in_order() -> None:
    characters = ["", "a", "中", "7", "é", "~", " "]
    keep = ocr.ascii_classes(characters)
    assert keep == [0, 1, 3, 5, 6]
    # The space stays implicit in the trimmed dictionary, as PaddleOCR adds it back.
    assert ocr.trimmed_dictionary(characters, keep) == ["a", "7", "~"]


def test_trimmed_dictionary_round_trips_through_characters_from(tmp_path: Path) -> None:
    characters = ["", "x", "ب", "Y", " "]
    keep = ocr.ascii_classes(characters)
    yml = tmp_path / "inference.yml"
    lines = "".join(f"  - {c}\n" for c in ocr.trimmed_dictionary(characters, keep))
    yml.write_text("PostProcess:\n  character_dict:\n" + lines, encoding="utf-8")
    assert ocr.characters_from(yml, len(keep)) == [characters[i] for i in keep]
