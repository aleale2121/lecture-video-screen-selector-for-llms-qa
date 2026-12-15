from pathlib import Path

from lectureprep.datasets.m3av import (
    Lecture,
    Screen,
    SpeechSegment,
    guess_content_type,
    screen_candidates,
    speech_check_candidates,
)


def lecture() -> Lecture:
    speech = [
        SpeechSegment(
            0,
            10,
            "so this is our update rule and the step size controls how far we move",
            "So this is our update rule, and the step size controls how far we move.",
            [],
        )
    ]
    screens = [
        Screen(
            Path("a.jpg"),
            0,
            10,
            "Gradient descent\n\\theta \\leftarrow \\theta - \\eta \\nabla L(\\theta)\n"
            "\\eta: step size\nCS 101",
            "",
            "mathpix",
        ),
        Screen(Path("b.jpg"), 10, 20, "Summary\nCS 101", "", "mathpix"),
        Screen(Path("c.jpg"), 20, 30, "Questions?\nCS 101", "", "mathpix"),
        Screen(Path("d.jpg"), 30, 40, "\\begin{aligned}\n\\end{aligned}\nCS 101", "", "mathpix"),
    ]
    return Lecture("TEST-0001", "TEST", "", speech, screens)


def test_equation_is_shown_only_and_footer_is_dropped():
    candidates = screen_candidates(lecture(), margin=0)
    assert [c["screen_index"] for c in candidates] == [0, 1, 2]
    first = candidates[0]
    assert "\\theta \\leftarrow \\theta - \\eta \\nabla L(\\theta)" in first["shown_only"]
    assert "CS 101" not in first["shown_only"]
    assert "\\eta: step size" not in first["shown_only"]
    assert first["content_type_guess"] == "equation"
    assert first["timestamp"] == "00:00:05"


def test_content_type_guesses():
    assert guess_content_type("theta <- theta - eta * grad L(theta)") == "equation"
    assert guess_content_type("x > 0, t > 0") == "equation"
    assert guess_content_type("for all n, we have f(n) = 2") == "equation"
    assert guess_content_type("for i in range(10):") == "code"
    assert guess_content_type("1 from Bio.Seq import Seq 2 my_dna = Seq('RRG')") == "code"
    assert guess_content_type("| model | acc | cost |") == "table"
    assert guess_content_type("0.61 0.72 0.55 0.80") == "table"
    assert guess_content_type("The proof follows from compactness.") == "prose"
    assert guess_content_type("kd n=6") == "prose"
    assert guess_content_type("CHI '21, May 8-13, 2021, Yokohama, Japan") == "prose"
    assert guess_content_type("# of HSC Clones") == "prose"
    assert guess_content_type("mPFC -> NAc") == "prose"
    assert guess_content_type("p38/JNK-P") == "prose"
    assert guess_content_type("J.Kasting(2004)Scientific American") == "prose"
    assert guess_content_type("Wednesday, November 13, 2013 3: 00 p.m.") == "prose"
    assert guess_content_type("OND\\CDER\\DNP (Div Neurology Products)") == "prose"
    assert guess_content_type("PD-1++ LAG3+ TIM3+") == "prose"
    assert guess_content_type("0=HO=>Signaling") == "prose"
    assert guess_content_type("items.forEach((x) => { total++; })") == "code"
    assert guess_content_type("6 my_str.translate(tbl)") == "code"
    assert guess_content_type("def f(x, y): z=0 for val in x: if val<y: z+=1") == "code"
    assert guess_content_type("Cronan.J.E.etal(2005)Adv.Microb.Physiol.50.103-146") == "prose"
    assert guess_content_type("pen.paper(e.g. vocabulary sheet) and a whiteboard") == "prose"


def test_speech_check_finds_a_line_that_was_fully_spoken():
    speech = [
        SpeechSegment(0, 10, "", "The step size controls how far we move each iteration.", [])
    ]
    screens = [
        Screen(Path("a.jpg"), 0, 10, "Step size controls how far we move\nMomentum term", "", "x"),
    ]
    found = speech_check_candidates(Lecture("T-1", "T", "", speech, screens), margin=0)
    assert found[0]["spoken_lines"] == ["Step size controls how far we move"]
