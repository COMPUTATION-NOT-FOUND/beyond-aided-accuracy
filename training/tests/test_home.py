from __future__ import annotations

from roshni_train.home import (
    Found,
    Tally,
    Truth,
    across_classes,
    area,
    choose_public,
    frame_lines,
    overlap,
    report,
    tally,
)

BOX = (0.0, 0.0, 0.5, 0.5)
FAR = (0.6, 0.6, 0.9, 0.9)


def test_a_label_outside_our_classes_is_left_out_and_counted() -> None:
    entry = {
        "w": 100,
        "h": 100,
        "boxes": [["book", 0, 0, 50, 50], ["surface", 0, 0, 100, 100]],
    }
    lines, left = frame_lines(entry, {"book": 7})
    assert lines == ["7 0.250000 0.250000 0.500000 0.500000"]
    assert left == {"surface": 1}


def test_overlap_of_same_box_is_one_and_of_far_boxes_is_zero() -> None:
    assert overlap(BOX, BOX) == 1.0
    assert overlap(BOX, FAR) == 0.0


def test_two_boxes_on_one_truth_give_one_hit_and_one_extra() -> None:
    tallies: dict[int, Tally] = {}
    tally([Truth(1, BOX)], [Found(1, 0.9, BOX), Found(1, 0.8, BOX)], tallies)
    assert (tallies[1].hits, tallies[1].missed, tallies[1].extra) == (1, 0, 1)


def test_the_wrong_class_is_a_miss_and_an_extra() -> None:
    tallies: dict[int, Tally] = {}
    tally([Truth(1, BOX)], [Found(2, 0.9, BOX)], tallies)
    assert tallies[1].missed == 1
    assert tallies[2].extra == 1


def test_across_classes_keeps_the_stronger_box() -> None:
    kept = across_classes([Found(1, 0.5, BOX), Found(2, 0.9, BOX), Found(3, 0.4, FAR)], 0.7)
    assert [k.cls for k in kept] == [2, 3]


def test_report_keeps_unlabelled_classes_out_of_the_totals() -> None:
    tallies = {0: Tally(1, 1, 2), 1: Tally(0, 0, 5)}
    out = report(tallies, ["book", "kite"])
    assert out["recall"] == 0.5
    assert out["extra"] == 2
    assert out["other_classes"] == {"kite": 5}


def test_a_rare_class_is_kept_when_the_sample_is_small() -> None:
    classes = {f"common{i}": {1} for i in range(50)}
    classes["rare"] = {2}
    chosen = choose_public(classes, 3, 1, seed=0)
    assert "rare" in chosen
    assert len(chosen) == 3


def test_the_sample_does_not_change_between_runs() -> None:
    classes = {f"image{i}": {i % 3} for i in range(30)}
    assert choose_public(classes, 10, 2, 1) == choose_public(classes, 10, 2, 1)


def test_area_counts_only_the_part_inside_the_frame() -> None:
    assert area(BOX) == 0.25
    assert area((-1.0, -1.0, 0.5, 0.5)) == 0.25
