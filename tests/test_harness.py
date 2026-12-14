from pathlib import Path

from lectureprep.harness import conditions, grade


def test_each_condition_sends_its_material():
    frames = [Path("a.jpg"), Path("b.jpg")]
    c0 = conditions.build("c0", "What?", "said words", "slide words", frames)
    assert c0["images"] == [] and c0["input_mode"] == "text"
    assert "said words" in c0["prompt"] and "slide words" not in c0["prompt"]
    assert "SCREEN:" in c0["prompt"]
    c1 = conditions.build("c1", "What?", "said words", "slide words", frames)
    assert c1["images"] == frames and "said words" not in c1["prompt"]
    assert "SCREEN:" not in c1["prompt"]
    c2 = conditions.build("c2", "What?", "said words", "slide words", frames)
    assert c2["input_mode"] == "frames" and c2["sound_sent"] is False
    c4 = conditions.build("c4", "What?", "said words", "slide words", frames)
    assert "said words" in c4["prompt"] and "slide words" in c4["prompt"]
    assert c4["n_frames"] == 2


def test_video_capable_model_gets_no_frames_and_keeps_sound():
    built = conditions.build("c2", "q", "t", "s", [Path("a.jpg")], accepts_video=True)
    assert built["images"] == [] and built["input_mode"] == "video" and built["sound_sent"]


def test_grade_numbers_words_and_refusals():
    assert grade.correct("75,100 discharge records", "75,100 discharge records")
    assert not grade.correct("about 75,000 records", "75,100 discharge records")
    assert grade.correct("Harassment and IPV", "Harassment, IPV")
    assert not grade.correct("Bullying", "Harassment, IPV")
    assert not grade.correct("NOT IN THE MATERIAL\nSCREEN: yes", "anything")
    assert grade.correct("Radio, television, newspapers\nSCREEN: no", "Radio Television Newspapers")
    assert grade.correct("No.", "No coupling with host")
    assert not grade.correct("Yes, partly", "No coupling with host")
    assert grade.correct("1.39 × 10⁸", "1.39×10^8")
    assert grade.correct("Corrected: n=10; mutant: n=14.", "LQT2 corr n=10; LQT2 N996l n=14")
    assert grade.correct(
        "0.8–1.3 minutes; 0.6–1.3 minutes", "R = 0.8-1.3minutes; A = 0.6-1.3 minutes"
    )
    assert not grade.correct("96 clones", "96/146 clones")
    assert grade.probe("Radio\nSCREEN: yes") == "yes"
    assert grade.probe("Radio") is None


def test_every_key_goes_to_the_judge():
    from lectureprep.harness import judge

    assert judge.needs_judge("75,100 discharge records")
    assert judge.needs_judge("No coupling with host")
    assert judge.needs_judge("mRNA")
    assert not judge.needs_judge("")
    assert judge.needs_judge("eguipment")
    assert judge.needs_judge("Pharmacological screening; Toxicity tests")
    assert judge.parse("Same.") == "same"
    assert judge.parse("It is partly right") == "partly"
    assert judge.parse("") == "different"
