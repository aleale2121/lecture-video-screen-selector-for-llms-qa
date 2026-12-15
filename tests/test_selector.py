from pathlib import Path

import numpy as np

from lectureprep.wrapper.screens.detect import Shot
from lectureprep.wrapper.screens.selector import NEW, NONE, SAME, added_only, removed, walk


def shots(n):
    return [Shot(i, float(10 * i), float(10 * i + 10), Path(f"{i:03d}.jpg")) for i in range(n)]


def scripted(answers):
    seen = []

    def decide(held, i):
        seen.append((held, i))
        return answers[i], [0.0, 0.0, 0.0]

    return decide, seen


def test_new_slides_are_all_kept():
    decide, _ = scripted({1: NEW, 2: NEW})
    kept, decisions = walk(shots(3), decide)
    assert [s.index for s in kept] == [0, 1, 2]
    assert [d["answer"] for d in decisions] == [NEW, NEW, NEW]


def test_same_slide_replaces_the_held_one_and_keeps_its_start():
    # 0 is a slide, 1 and 2 are fuller views of it, 3 is the next slide.
    decide, seen = scripted({1: SAME, 2: SAME, 3: NEW})
    kept, _ = walk(shots(4), decide)
    assert [s.index for s in kept] == [2, 3]
    assert (kept[0].start, kept[0].end) == (0.0, 30.0)
    assert seen == [(0, 1), (1, 2), (2, 3)]


def test_no_slide_is_dropped_and_the_held_slide_stays():
    decide, seen = scripted({1: NONE, 2: NONE, 3: SAME})
    kept, decisions = walk(shots(4), decide)
    assert [s.index for s in kept] == [3]
    assert kept[0].start == 0.0
    assert seen == [(0, 1), (0, 2), (0, 3)]
    assert [d["answer"] for d in decisions] == [NEW, NONE, NONE, SAME]


def test_no_shots():
    assert walk([], None) == ([], [])


def slide(*rows):
    view = np.ones((144, 256), dtype=np.float32)
    for row in rows:
        view[row : row + 4, 20:200] = 0.1  # a line of text
    return view


def test_a_line_added_to_a_slide_removes_nothing():
    assert removed(slide(30), slide(30, 60)) == 0.0


def test_a_replaced_line_counts_as_removed():
    assert removed(slide(30, 60), slide(30, 100)) > 0.3


def busy(*rows):
    view = np.ones((144, 256), dtype=np.float32)
    # A grid of edges that never change: a frame, a logo, a camera window.
    view[64:140:4, :] = 0.1
    view[64:140, ::4] = 0.1
    for row in rows:
        view[row : row + 4, 20:100] = 0.1
    return view


def test_a_slide_replaced_on_the_same_design_is_not_added_only():
    assert removed(busy(20), busy(40)) <= 0.05
    assert not added_only(busy(20), busy(40))
    assert added_only(busy(20), busy(20, 40))
