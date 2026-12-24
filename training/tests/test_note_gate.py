from __future__ import annotations

from collections import Counter

import numpy as np

from roshni_train import note_gate as g

LEFT = (0.05, 0.2, 0.45, 0.8)
RIGHT = (0.55, 0.2, 0.95, 0.8)
IMAGE = np.zeros((100, 100, 3), np.uint8)


def note(value: int, box: g.Box) -> dict[str, object]:
    return {"value": str(value), "box": list(box), "visible": 1.0}


def reads(*answers: int | None) -> g.Reader:
    queue = list(answers)
    return lambda _image: queue.pop(0)


def test_overlap_matches_the_app() -> None:
    assert g.overlap(LEFT, RIGHT) == 0
    assert abs(g.overlap((0, 0, 1, 1), (0, 0, 1, 0.5)) - 0.5) < 1e-9


def test_crop_adds_the_margin_and_stays_in_the_frame() -> None:
    assert g.crop(IMAGE, (0.2, 0.2, 0.4, 0.4)).shape[:2] == (22, 22)
    assert g.crop(IMAGE, (0.0, 0.0, 1.0, 1.0)).shape[:2] == (100, 100)


def test_under_two_boxes_reads_the_whole_frame() -> None:
    verdict = g.decide(IMAGE, [LEFT], reads(500))
    assert (verdict.path, verdict.amounts) == ("whole", (500,))


def test_one_box_falls_back_to_the_whole_frame() -> None:
    verdict = g.decide(IMAGE, [LEFT], reads(None, 100))
    assert verdict.amounts == (100,)


def test_a_note_split_by_a_finger_is_one_note() -> None:
    # D-095. Same boxes as NoteFinderTest, as (left, top, right, bottom).
    left, right = (0.1, 0.35, 0.48, 0.7), (0.52, 0.36, 0.9, 0.7)
    verdict = g.decide(IMAGE, [left, right], reads(500))
    assert (verdict.path, verdict.amounts) == ("whole", (500,))
    assert len(g.merge_split([left, right], 2.0)) == 2
    assert len(g.merge_split([LEFT, RIGHT], 1.0)) == 2
    top, bottom = (0.3, 0.1, 0.65, 0.48), (0.3, 0.52, 0.65, 0.9)
    assert len(g.merge_split([top, bottom], 1.0)) == 1


def test_a_jumble_reads_nothing() -> None:
    verdict = g.decide(IMAGE, [(0.1, 0, 0.6, 1), (0.2, 0, 0.7, 1)], reads())
    assert (verdict.path, verdict.amounts) == ("spread", ())


def test_several_reads_left_to_right() -> None:
    verdict = g.decide(IMAGE, [RIGHT, LEFT], reads(500, 100))
    assert verdict.path == "several"
    assert verdict.boxes == (LEFT, RIGHT)
    assert verdict.amounts == (500, 100)


def test_right_values_give_a_right_total() -> None:
    verdict = g.Verdict("several", (LEFT, RIGHT), (500, 100))
    counts = g.score(verdict, [note(100, RIGHT), note(500, LEFT)])
    assert counts["right"] == 2
    assert counts["totals"] == 1
    assert counts["totals_wrong"] == 0


def test_a_wrong_value_is_a_wrong_total() -> None:
    verdict = g.Verdict("several", (LEFT, RIGHT), (500, 50))
    counts = g.score(verdict, [note(500, LEFT), note(100, RIGHT)])
    assert counts["wrong"] == 1
    assert counts["totals_wrong"] == 1
    assert counts["totals_short"] == 0
    assert counts["totals_value"] == 1


def test_a_missed_note_makes_the_total_wrong() -> None:
    third = (0.4, 0.85, 0.6, 0.99)
    verdict = g.Verdict("several", (LEFT, RIGHT), (500, 100))
    counts = g.score(verdict, [note(500, LEFT), note(100, RIGHT), note(10, third)])
    assert counts["unreached"] == 1
    assert counts["totals_wrong"] == 1
    assert counts["totals_short"] == 1
    assert counts["totals_value"] == 0


def test_an_unsure_note_says_no_total() -> None:
    verdict = g.Verdict("several", (LEFT, RIGHT), (500, None))
    counts = g.score(verdict, [note(500, LEFT), note(100, RIGHT)])
    assert counts["unsure"] == 1
    assert counts["totals"] == 0


def test_a_box_on_nothing_is_a_ghost() -> None:
    verdict = g.Verdict("several", (LEFT, RIGHT), (500, 100))
    counts = g.score(verdict, [note(500, LEFT)])
    assert counts["ghost_said"] == 1
    assert counts["totals_value"] == 1


def test_one_value_for_many_notes_is_counted() -> None:
    counts = g.score(g.Verdict("whole", (), (500,)), [note(500, LEFT), note(100, RIGHT)])
    assert counts["unreached"] == 2
    assert counts["one_said_for_many"] == 1


def test_empty_scene_with_a_value_is_counted() -> None:
    assert g.score(g.Verdict("whole", (), (500,)), [])["empty_said"] == 1
    assert g.score(g.Verdict("whole", (), (None,)), [])["empty_refused"] == 1


def test_clear_needs_two_notes_in_plain_view() -> None:
    plain = {"layout": "side", "hidden": 0, "notes": [note(10, LEFT), note(20, RIGHT)]}
    assert "clear" in g.groups_of(plain)
    assert "clear" not in g.groups_of({**plain, "hidden": 1})
    assert "clear" not in g.groups_of({**plain, "notes": [note(10, LEFT)]})


def test_passed_applies_each_limit() -> None:
    good = Counter(notes=100, right=96, wrong=0)
    assert all(g.passed({"clear": good, "all": good}).values())
    bad = Counter(notes=100, right=94, wrong=1, totals_value=1)
    assert g.passed({"clear": bad, "all": bad}) == {"right": False, "wrong": False, "totals": False}


def test_each_value_is_counted_on_its_own() -> None:
    verdict = g.Verdict("several", (LEFT, RIGHT), (5000, None))
    counts = g.score(verdict, [note(5000, LEFT), note(1000, RIGHT)])
    assert counts["right_5000"] == 1
    assert counts["unsure_1000"] == 1


def test_a_box_mostly_inside_another_is_a_jumble() -> None:
    assert g.jumbled([(0.1, 0.1, 0.9, 0.9), (0.4, 0.4, 0.6, 0.6)])
    assert not g.jumbled([LEFT, RIGHT])


def test_touching_boxes_with_one_value_are_both_unsure() -> None:
    boxes = [(0.1, 0.2, 0.5, 0.8), (0.4, 0.2, 0.9, 0.8)]
    verdict = g.decide(IMAGE, boxes, reads(100, 100))
    assert verdict.amounts == (None, None)


def test_separate_boxes_with_one_value_stay_sure() -> None:
    assert g.decide(IMAGE, [LEFT, RIGHT], reads(500, 500)).amounts == (500, 500)


def test_twins_leave_other_amounts_alone() -> None:
    boxes = [(0.1, 0, 0.4, 1), (0.35, 0, 0.6, 1), (0.7, 0, 0.9, 1)]
    assert g.without_twins(boxes, [100, 100, 500]) == (None, None, 500)


def test_two_unsure_boxes_are_not_twins() -> None:
    boxes = [(0.1, 0, 0.5, 1), (0.4, 0, 0.9, 1)]
    assert g.without_twins(boxes, [None, None]) == (None, None)


def test_a_short_total_alone_passes_the_totals_limit() -> None:
    good = Counter(notes=100, right=96, totals_wrong=1, totals_short=1)
    assert g.passed({"clear": good, "all": good})["totals"]
