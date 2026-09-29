from lectureprep.records import from_timestamp, to_timestamp, validate

GOOD = {
    "item_id": "s1_0001",
    "lecture_id": "MLS-03E08",
    "source": "m3av",
    "video_ref": "https://www.youtube.com/watch?v=yYlOzMXA0Vs",
    "timestamp": "00:06:35",
    "clip_start": 365.0,
    "clip_end": 425.0,
    "style": "slides",
    "speech_window": "so we may now assume we have sequences",
    "slide_text": ["Proof, cont.", "d(f(a_n), f(b_n)) >= epsilon for all n"],
    "shown_only": ["d(f(a_n), f(b_n)) >= epsilon for all n"],
    "content_type": "equation",
    "kind": "shown_only",
    "question": "What inequality is shown on the slide?",
    "answer_key": "d(f(a_n), f(b_n)) \\geq \\varepsilon",
    "grade_mode": "normalized",
    "verified": False,
    "notes": "",
}


def test_good_item_passes():
    assert validate(GOOD) == []


def test_broken_item_lists_each_problem():
    bad = {**GOOD, "timestamp": "6:35", "clip_end": 100.0, "style": "chalk"}
    problems = validate(bad)
    assert len(problems) == 3
    assert any("timestamp" in p for p in problems)
    assert any("clip" in p for p in problems)
    assert any("style" in p for p in problems)


def test_study2_needs_its_fields():
    assert any(p == "missing change_type" for p in validate(GOOD, study="study2"))
    item = {
        **GOOD,
        "original_claim": "theta - eta * grad",
        "changed_claim": "theta + eta * grad",
        "change_type": "sign",
        "error_location": "slide",
        "real_mistake": False,
        "popularity": "popular",
        "altered_asset": "data/cache/altered/s2_0001_frames",
        "errata_source": "",
    }
    assert validate(item, study="study2") == []


def test_timestamps_round_trip():
    assert to_timestamp(3725.4) == "01:02:05"
    assert from_timestamp("01:02:05") == 3725.0
