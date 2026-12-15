import numpy as np

from lectureprep.wrapper.screens import detect


def frames(*blocks):
    # Each block is (grey level, seconds); a frame sequence of flat frames at those levels.
    out = [np.full((36, 64), level, dtype=np.uint8) for level, n in blocks for _ in range(n)]
    return np.stack(out)


def test_slides_new_screen_after_each_spike_once():
    seq = frames((20, 5), (120, 1), (200, 6), (60, 5))
    # The one-frame flash between 20 and 200 is a transition: it spikes twice, counts once.
    assert detect.slide_changes(detect.differences(seq), threshold=8.0) == [0, 6, 12]


def test_slides_ignore_a_moving_speaker():
    rng = np.random.default_rng(1)
    base = np.full((36, 64), 100, dtype=np.uint8)
    seq = np.stack([np.clip(base + rng.integers(-4, 5, base.shape), 0, 255) for _ in range(30)])
    seq = seq.astype(np.uint8)
    assert detect.slide_changes(detect.differences(seq), threshold=8.0) == [0]


def test_whiteboard_screen_ends_before_the_erase():
    seq = frames((255, 3))
    inked = seq.copy()
    inked[:, 10:30, 10:50] = 0  # writing on the board
    full = np.concatenate([seq, inked, inked, seq, seq])  # written for 6 s, erased, blank 6 s
    starts = detect.whiteboard_changes(detect.ink(full), drop=0.12)
    assert starts == [0, 9]


def test_screen_recording_new_screen_once_still():
    seq = frames((10, 3), (50, 1), (90, 1), (130, 1), (130, 6), (170, 1), (170, 4))
    starts = detect.screen_rec_changes(detect.differences(seq), threshold=8.0, still_sec=3)
    assert starts[0] == 0 and len(starts) == 3
    assert starts[1] == 5 and starts[2] == 12


def test_changes_drop_screens_shorter_than_the_minimum():
    seq = frames((20, 5), (200, 1), (20, 5))
    starts = detect.changes(seq, "slides", {"min_screen_sec": 2.0, "fps": 1})
    assert starts == [0, 6]


def test_a_line_added_to_a_slide_reopens_the_screen():
    seq = frames((240, 30))
    seq[10:, 20:22, 5:45] = 170  # one faint line of text appears at second 10
    assert detect.slide_changes(detect.differences(seq), threshold=5.0) == [0]
    # It is seen once it has held still for two seconds.
    assert detect.build_changes(seq, [0], share=0.01, gap=5) == [12]


def test_a_camera_window_that_never_holds_still_reopens_nothing():
    rng = np.random.default_rng(2)
    seq = frames((240, 30))
    seq[:, 10:30, 44:64] = rng.integers(0, 255, (30, 20, 20))  # the speaker, moving all the time
    assert detect.build_changes(seq, [0], share=0.01, gap=5) == []
