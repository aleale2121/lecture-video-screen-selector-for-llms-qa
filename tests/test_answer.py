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
