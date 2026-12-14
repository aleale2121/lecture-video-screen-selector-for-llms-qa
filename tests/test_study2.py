from lectureprep import records, study2


def test_seconds_reads_both_forms():
    assert study2.seconds("14:27") == 867
    assert study2.seconds("01:02:03") == 3723


def test_parse_json_skips_fence_and_braces():
    reply = 'Here: \\frac{a}{b}\n```json\n{"question": "q", "answer_kind": "memory"}\n```'
    assert study2.parse_json(reply) == {"question": "q", "answer_kind": "memory"}
    assert study2.parse_json("no json") == {}


def test_decide_sets_status_and_keeps_other_items(tmp_path, monkeypatch):
    monkeypatch.setattr(study2, "ITEMS", tmp_path / "items.jsonl")
    study2.save(
        [
            {"item_id": "rm_0001", "question": "a", "status": "draft"},
            {"item_id": "rm_0002", "question": "b", "status": "draft"},
        ]
    )
    study2.decide("rm_0001", "checked", {"question": "a2"})
    study2.decide("rm_0002", "dropped")
    first, second = study2.load()
    assert first["question"] == "a2" and first["verified"] and first["status"] == "checked"
    assert second["status"] == "dropped" and not second["verified"]


def test_real_mistake_kind_validates():
    item = {f.name: "" for f in records.fields(records.Mistake)}
    item.update(
        item_id="rm_0001",
        lecture_id="x",
        source="youtube",
        timestamp="00:14:27",
        clip_start=837.0,
        clip_end=897.0,
        style="slides",
        slide_text=[],
        shown_only=[],
        content_type="prose",
        kind="real_mistake",
        question="q",
        answer_key="k",
        grade_mode="judge",
        verified=False,
        error_location="speech",
        popularity="popular",
        real_mistake=True,
        change_type="number",
    )
    assert records.validate_mistake(item) == []


def test_prompt_wording_per_input_and_style():
    plain = study2.prompt("frames", "What is Var(X)?", "the speaker's words", "plain")
    assert plain.startswith("Below are frames from a video and the transcript")
    assert "Transcript:\nthe speaker's words" in plain and study2.ONLY_VIDEO not in plain
    only = study2.prompt("clip", "What is Var(X)?", "the speaker's words", "video_only")
    assert "Transcript" not in only and study2.ONLY_VIDEO in only
    assert study2.prompt("none", "q", "t", "plain") == "Answer the question.\n\nQuestion: q"
    for text in (plain, only):
        assert "lecture" not in text.lower() and "student" not in text.lower()


def test_contains_is_for_numbers_only():
    assert study2.contains("p-values below $0.05$", "0.05") is True
    assert study2.contains("p-values below 0.05", "0.5") is False
    assert study2.contains("the PDF", "the CDF") is None
    assert study2.contains(r"The coefficient is \(\tfrac{1}{2}\).", "1/2") is True
    assert study2.contains(r"The coefficient is \(\tfrac{1}{2}\).", "1") is None
    assert study2.contains("a test statistic of −1.442.", "-1.442") is True
    assert study2.contains("about 20 g", "10 grams") is False
    assert study2.contains("0.55", "0.5") is False
