"""D-073. The pure parts of the note finder's data build."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest

from roshni_train import note_detect as nd


def note_mask(height: int = 300, width: int = 400) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    cv2.rectangle(mask, (100, 100), (300, 200), 255, cv2.FILLED)
    return mask


def plain_note(colour: int = 200) -> np.ndarray:
    return np.dstack([np.full((100, 210, 3), colour, np.uint8), np.full((100, 210), 255, np.uint8)])


def test_rf_value_reads_rupee_classes_and_drops_the_stray_class() -> None:
    assert nd.rf_value("500Rupee") == "500"
    assert nd.rf_value("10-20-50-100-500-1000-5000") is None


def test_roboflow_copies_of_one_photo_share_a_key() -> None:
    a = nd.rf_source("IMG_1_jpg.rf.7949eb")
    assert a == nd.rf_source("IMG_1_jpg.rf.7caa32")
    assert a != nd.rf_source("IMG_2_jpg.rf.7949eb")


def test_hash_split_is_stable_and_uses_all_splits() -> None:
    assert nd.hash_split("home:1") == nd.hash_split("home:1")
    assert {nd.hash_split(f"home:{i}") for i in range(500)} == set(nd.SPLITS)


def test_a_solid_note_shape_passes() -> None:
    shape = nd.largest_shape(note_mask())
    assert shape is not None
    assert nd.shape_is_note(shape, 300, 400)


def test_a_shape_on_the_frame_edge_fails() -> None:
    mask = np.zeros((300, 400), np.uint8)
    cv2.rectangle(mask, (0, 100), (200, 200), 255, cv2.FILLED)
    shape = nd.largest_shape(mask)
    assert shape is not None
    assert not nd.shape_is_note(shape, 300, 400)


def test_a_ragged_shape_fails() -> None:
    mask = note_mask()
    cv2.rectangle(mask, (100, 100), (220, 165), 0, cv2.FILLED)
    shape = nd.largest_shape(mask)
    assert shape is not None
    assert not nd.shape_is_note(shape, 300, 400)


def test_cut_from_mask_levels_the_note() -> None:
    image = np.full((300, 400, 3), 90, np.uint8)
    turn = cv2.getRotationMatrix2D((200, 150), 30, 1.0)
    mask = cv2.warpAffine(note_mask(), turn, (400, 300), flags=cv2.INTER_NEAREST)
    note = nd.cut_from_mask(image, mask)
    assert note is not None
    assert note.shape[2] == 4
    assert note.shape[1] > note.shape[0]


def test_empty_mask_gives_no_cutout() -> None:
    assert nd.cut_from_mask(np.zeros((30, 40, 3), np.uint8), np.zeros((30, 40), np.uint8)) is None


@pytest.mark.parametrize("layout", sorted(nd.LAYOUT_WEIGHTS))
def test_every_layout_gives_one_spot_per_note(layout: str) -> None:
    count = 1 if layout == "single" else 3
    assert len(nd.spots(layout, count, random.Random(0))) == count


def test_a_note_mostly_hidden_is_left_out_of_the_labels() -> None:
    owner = np.full((100, 100), -1, np.int16)
    owner[:50, :50] = 0
    owner[90:, 90:] = 1
    placed = nd.resolve(owner, {0: 2500, 1: 2500})
    assert [p.index for p in placed] == [0]
    assert placed[0].box == (0.0, 0.0, 0.5, 0.5)


def test_a_later_paste_hides_the_note_under_it() -> None:
    canvas = np.zeros((200, 200, 3), np.float32)
    owner = np.full((200, 200), -1, np.int16)
    piece = np.full((80, 80, 4), 255, np.uint8)
    rng = random.Random(0)
    nd.paste(canvas, owner, piece, 100, 100, 0, rng)
    nd.paste(canvas, owner, piece, 100, 100, 1, rng)
    assert not (owner == 0).any()
    assert (owner == 1).sum() == 80 * 80


def test_paste_outside_the_canvas_does_nothing() -> None:
    canvas = np.zeros((50, 50, 3), np.float32)
    owner = np.full((50, 50), -1, np.int16)
    nd.paste(canvas, owner, np.full((10, 10, 4), 255, np.uint8), 500, 500, 0, random.Random(0))
    assert (owner == -1).all()


def test_scene_is_square_and_its_boxes_are_fractions() -> None:
    rng = random.Random(3)
    notes = [plain_note(), plain_note(120)]
    image, placed = nd.scene(notes, "side", [None, None], rng)
    assert image.shape == (nd.SIDE, nd.SIDE, 3)
    assert placed
    for p in placed:
        assert 0 <= p.box[0] < p.box[2] <= 1
        assert 0 <= p.box[1] < p.box[3] <= 1


def test_an_empty_scene_has_no_labels() -> None:
    image, placed = nd.scene([], "single", [None, None], random.Random(1))
    assert image.shape == (nd.SIDE, nd.SIDE, 3)
    assert placed == []


def test_label_lines_are_class_zero() -> None:
    lines = nd.label_lines([nd.Placed(0, (0.0, 0.0, 0.5, 0.5), 1.0)])
    assert lines == ["0 0.250000 0.250000 0.500000 0.500000"]


def test_pick_notes_gives_rare_values_a_fair_share() -> None:
    notes = (*((f"a{i}", "10") for i in range(50)), ("b", "5000"), ("c", "5000"))
    rng = random.Random(1)
    picks = [nd.pick_notes(notes, 1, rng)[0][1] for _ in range(400)]
    assert 150 < picks.count("5000") < 250


def test_pick_notes_never_repeats_and_stops_when_out() -> None:
    notes = (("a", "10"), ("b", "20"))
    assert sorted(nd.pick_notes(notes, 5, random.Random(1))) == sorted(notes)


def test_for_gate_moves_rf_val_and_drops_shared_sources() -> None:
    def cut(origin: str, split: str, photo: str) -> dict[str, str]:
        return {"origin": origin, "split": split, "photo": photo}

    out = nd.for_gate(
        [
            cut("rf", "val", "x/a_jpg.rf.123.jpg"),
            cut("rf", "val", "x/b_jpg.rf.456.jpg"),
            cut("rf", "train", "x/c_jpg.rf.789.jpg"),
            cut("pk_currency", "val", "x/d.jpg"),
        ],
        {"b_jpg"},
    )
    assert [c["split"] for c in out] == ["test", "train", "val"]
