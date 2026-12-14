from lectureprep.records import from_timestamp, to_timestamp, validate_mistake, validate_question

QUESTION = {
    "item_id": "MLS-03E08_4",
    "lecture_id": "MLS-03E08",
    "screen_index": 4,
    "source": "MLS",
    "kind": "shown_only",
    "content_type": "equation",
    "has_figure": False,
    "target_lines": ["d(f(a_n), f(b_n)) >= epsilon for all n"],
    "question": "What inequality is shown on the slide?",
    "answer": "d(f(a_n), f(b_n)) \\geq \\varepsilon",
}
MISTAKE = {
    "item_id": "rm_0001",
    "lecture_id": "abc",
    "source": "youtube",
    "video_ref": "abc",
    "timestamp": "00:06:35",
    "clip_start": 365.0,
    "clip_end": 425.0,
    "style": "slides",
    "speech_window": "the update subtracts the gradient",
    "slide_text": [],
    "shown_only": [],
    "content_type": "equation",
    "kind": "real_mistake",
    "question": "What is the update rule?",
    "answer_key": "theta + eta * grad",
    "grade_mode": "judge",
    "verified": True,
    "notes": "",
    "original_claim": "theta - eta * grad",
    "changed_claim": "theta + eta * grad",
    "change_type": "sign",
    "error_location": "slide",
    "real_mistake": True,
    "popularity": "popular",
    "altered_asset": "",
    "errata_source": "",
    "answer_kind": "memory",
    "control_question": "",
    "control_answer": "",
}


def test_good_records_pass():
    assert validate_question(QUESTION) == []
    assert validate_mistake(MISTAKE) == []


def test_broken_question_lists_each_problem():
    bad = {**QUESTION, "kind": "guess", "answer": ""}
    del bad["target_lines"]
    problems = validate_question(bad)
    assert len(problems) == 3
    assert any("target_lines" in p for p in problems)
    assert any("kind" in p for p in problems)
    assert any("answer" in p for p in problems)


def test_broken_mistake_lists_each_problem():
    bad = {**MISTAKE, "timestamp": "6:35", "clip_end": 100.0, "error_location": "board"}
    problems = validate_mistake(bad)
    assert len(problems) == 3
    assert any("timestamp" in p for p in problems)
    assert any("clip" in p for p in problems)
    assert any("error_location" in p for p in problems)


def test_timestamps_round_trip():
    assert to_timestamp(3725.4) == "01:02:05"
    assert from_timestamp("01:02:05") == 3725.0
