from lectureprep.testset.cleaning import clean_candidates, is_fragment, is_statement

FORMULA = "theta <- theta - eta * grad L(theta)"
STATEMENT = "Participants completed the task faster with haptic feedback enabled"


def candidate(lecture: str, index: int, shown: list[str], **extra) -> dict:
    return {
        "lecture_id": lecture,
        "screen_index": index,
        "n_screens": 10,
        "slide_text": shown,
        "shown_only": shown,
        "shown_only_types": [],
        "content_type_guess": "prose",
        "low_overlap": [],
        **extra,
    }


def test_fragments():
    assert is_fragment("2X") and is_fragment("Null") and is_fragment("---")
    assert not is_fragment("Proof") and not is_fragment("step size")


def test_statements_are_not_names_labels_or_references():
    assert is_statement(STATEMENT)
    assert not is_statement("Dora M. Dumont Christopher Wildeman Hedwig Lee Annie Gjelsvik")
    assert not is_statement("Xing et al, Nature Medicine 2014, a study of hair regrowth in mice")
    assert not is_statement("Department of Computer Science at the University of Somewhere")
    assert not is_statement("Task Completion Time")


def test_clean_drops_duplicates_and_fragments_and_merges_builds():
    rows = [
        candidate("L", 1, [STATEMENT, STATEMENT, "2X"]),
        candidate("L", 2, [STATEMENT, FORMULA]),
        candidate("L", 5, ["5mm", "Null"]),
        candidate("M", 3, [STATEMENT]),
    ]
    clean = clean_candidates(rows)
    assert [(c["lecture_id"], c["screen_index"]) for c in clean] == [("L", 2), ("M", 3)]
    assert clean[0]["shown_only"] == [STATEMENT, FORMULA]
    assert clean[0]["build_screens"] == [1]
    assert clean[0]["content_type_guess"] == "equation"


def test_a_screen_with_nothing_to_ask_about_is_dropped():
    rows = [
        candidate("L", 3, ["Steve Hodge", "Teddy Seyed", "Dartmouth", "Microsoft Research"]),
        candidate("L", 5, ["Steve Hodge", FORMULA]),
    ]
    clean = clean_candidates(rows)
    assert [c["screen_index"] for c in clean] == [5]
    assert clean[0]["usable_lines"] == [FORMULA]
    assert clean[0]["shown_only"] == ["Steve Hodge", FORMULA]


def test_title_and_closing_slides_are_dropped():
    rows = [
        candidate("L", 0, [FORMULA]),
        candidate("L", 9, [FORMULA]),
        candidate("L", 4, [FORMULA], slide_text=["Acknowledgements", FORMULA]),
        candidate("L", 6, [FORMULA]),
    ]
    assert [c["screen_index"] for c in clean_candidates(rows)] == [6]


def test_a_figure_is_kept_for_the_image_even_with_short_labels():
    rows = [candidate("L", 4, ["Week 0", "Week 2", "Remethylation"], figure_like=True)]
    clean = clean_candidates(rows)
    assert clean[0]["usable_lines"] == []
    assert clean[0]["content_type_guess"] == "diagram"
