from lectureprep.wrapper.merge import apply_fixes, merge, term_fixes
from lectureprep.wrapper.screens.reader import Reading
from lectureprep.wrapper.transcribe import Segment


def test_term_fix_takes_the_screen_spelling_but_not_inflections():
    terms = {"cardiomyocytes", "proteins", "insurance", "vulnerability"}
    known = terms
    text = "the cardio myocites, the protein, an instance of vulnerabilities here"
    assert term_fixes(text, terms, known) == []  # split, inflected and ordinary words stay
    fixes = term_fixes("the cardiomyocites form", terms, known)
    assert fixes == [("cardiomyocites", "cardiomyocytes")]
    assert apply_fixes("the cardiomyocites form", fixes) == "the cardiomyocytes form"


def test_merge_orders_by_time_and_records_the_fix():
    speech = [Segment(0, 4, "we look at cardiomyocites now"), Segment(100, 104, "later on")]
    screens = [
        {
            "index": 0,
            "start": 1,
            "end": 50,
            "lines": ["Cardiomyocytes", "$p = q$"],
            "reading": Reading(confidence=0.9),
            "fired": True,
            "reason": "figure",
            "description": "A heart cell, labelled.",
        }  # fmt: skip
    ]
    lines = merge("L", speech, "captions", screens)
    kinds = [(x.kind, x.t_start) for x in lines]
    assert kinds == [
        ("speech", 0),
        ("screen", 1),
        ("screen", 1),
        ("screen_desc", 1),
        ("speech", 100),
    ]
    assert lines[0].text == "we look at cardiomyocytes now"
    assert lines[0].term_fix == {"from": "cardiomyocites", "to": "cardiomyocytes"}
    assert (
        lines[2].latex == "$p = q$"
        and lines[3].source == "vision"
        and lines[3].rule1_reason == "figure"
    )
