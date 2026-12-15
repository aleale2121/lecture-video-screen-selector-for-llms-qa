from lectureprep.datasets import lectures, lpm


def test_segments_break_at_pauses_and_size():
    words = [(0.0, 0.4, "a"), (0.5, 0.9, "b"), (3.0, 3.4, "c")] + [
        (5.0 + i * 0.3, 5.2 + i * 0.3, f"w{i}") for i in range(30)
    ]
    out = lpm.segments(words, gap=1.0, size=25)
    assert [s.written for s in out[:2]] == ["a b", "c"]
    assert len(out) == 4 and out[2].written.startswith("w0") and out[3].written.endswith("w29")
    assert out[0].start == 0.0 and out[0].end == 0.9


def test_is_lpm_and_names():
    assert lpm.is_lpm("MLP-ml1-03") and not lpm.is_lpm("NIH-0001")
    assert lectures.SOURCE_NAMES["MLP"] == lpm.NAME
