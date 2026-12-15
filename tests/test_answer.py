from lectureprep.records import PreparedLine
from lectureprep.wrapper import answer


def test_request_kinds():
    assert answer.kind_of("notes") == "notes"
    assert answer.kind_of("Summary of the lecture") == "summary"
    assert answer.kind_of("make a quiz") == "quiz"
    assert answer.kind_of("What is the update rule at the end?") == "question"


def test_window_and_best_moment():
    lines = [
        PreparedLine("L", 0, 5, "speech", "welcome everyone"),
        PreparedLine("L", 600, 605, "speech", "now the update rule"),
        PreparedLine(
            "L", 600, 700, "screen", "$w = w - \\eta \\nabla L$ update rule", screen_id="L_003"
        ),
        PreparedLine("L", 2000, 2005, "speech", "thank you"),
    ]
    assert answer.best_moment(lines, "What is the update rule?") == 600
    chosen, window = answer.select(lines, "question", 600, window_min=5)
    assert [x.t_start for x in chosen] == [600, 600] and window == (300, 900)
    everything, none = answer.select(lines, "notes", None, 5)
    assert len(everything) == 4 and none is None
    assert "[00:10:00] shown:" in answer.render(chosen)


def test_answer_from_selected_screens(tmp_path, monkeypatch):
    lines = [
        PreparedLine("L", 0, 5, "speech", "welcome everyone"),
        PreparedLine("L", 600, 605, "speech", "now the update rule"),
        PreparedLine("L", 2000, 2005, "speech", "thank you"),
    ]
    summary = {
        "text_step": False,
        "screens": [
            {"index": 0, "start": 0, "end": 590, "frame": str(tmp_path / "000.jpg")},
            {"index": 3, "start": 590, "end": 700, "frame": str(tmp_path / "003.jpg")},
            {"index": 9, "start": 1900, "end": 2100, "frame": str(tmp_path / "009.jpg")},
        ],
    }
    shown = answer.screens_in(lines, summary, (300, 900))
    assert [frame.name for _, frame in shown] == ["000.jpg", "003.jpg"]
    prompt = answer.build_screens_prompt("question", "What is the rule?", lines[1:2], [0, 590])
    assert "2 screens are attached" in prompt and "00:09:50" in prompt

    sent = {}

    class Fake:
        @staticmethod
        def client():
            return None

    def call(complete, client, prompt, images, model):
        sent.update(prompt=prompt, images=images)
        return "w = w - lr * grad [00:09:50]", {"tokens_in": 1, "tokens_out": 1, "usd": 0.0}, False

    Fake.complete = None
    monkeypatch.setattr(answer.prepare, "load", lambda lecture_id: (lines, summary))
    monkeypatch.setattr(answer, "adapter", lambda provider: Fake)
    monkeypatch.setattr(answer.cache, "call", call)
    out = answer.answer("L", "What is the update rule?", "00:10:00", use="screens", log=lambda _: 0)
    assert out["n_frames"] == 2 and not out["rule2_fired"]
    assert "welcome" not in sent["prompt"] and "update rule" in sent["prompt"]

    # The prepared transcript cannot be asked for when the text step was not run.
    try:
        answer.answer("L", "What is the update rule?", use="text", log=lambda _: 0)
    except ValueError as error:
        assert "--to-text" in str(error)
    else:
        raise AssertionError("text was read from a lecture prepared without it")


def test_screens_named_by_older_summaries():
    lines = [
        PreparedLine("L", 600, 700, "screen", "update rule", screen_id="L_003"),
        PreparedLine("L", 600, 700, "screen_desc", "a plot", screen_id="L_003"),
    ]
    shown = answer.screens_in(lines, {}, None)
    assert len(shown) == 1 and shown[0][1].parts[-2:] == ("L", "003.jpg")
