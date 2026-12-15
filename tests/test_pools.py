from lectureprep.testset import pools


def candidate(lecture: str, index: int, source: str = "NIH", line: str = "x = y + z") -> dict:
    return {
        "lecture_id": lecture,
        "source": source,
        "screen_index": index,
        "n_screens": 10,
        "content_type_guess": "equation",
        "slide_text": [line],
        "shown_only": [line],
        "shown_only_types": ["equation"],
        "usable_lines": [line],
    }


def test_pools_group_by_type_with_the_lines_of_that_type():
    mixed = {
        **candidate("A", 4),
        "shown_only": ["x = y + z", "A full statement that nobody read out loud"],
        "shown_only_types": ["equation", "prose"],
        "usable_lines": ["x = y + z", "A full statement that nobody read out loud"],
    }
    by_type = pools.shown_only_pools([mixed])
    assert by_type["equation"][0]["target_lines"] == ["x = y + z"]


def test_a_figure_without_statements_is_targeted_through_its_labels():
    figure = {
        **candidate("A", 4),
        "content_type_guess": "diagram",
        "shown_only": ["Week 0", "Week 2"],
        "shown_only_types": ["prose", "prose"],
        "usable_lines": [],
    }
    assert pools.shown_only_pools([figure])["diagram"][0]["target_lines"] == ["Week 0", "Week 2"]


def test_speech_check_skips_title_slides_and_references():
    spoken = "Classical physics fails at the atomic scale of matter"
    rows = [
        {**candidate("A", 0), "spoken_lines": [spoken]},
        {**candidate("A", 4), "spoken_lines": ["Xing et al, Nature Medicine 2014"]},
        {**candidate("A", 5), "spoken_lines": [spoken]},
    ]
    assert [c["screen_index"] for c in pools.speech_check_pool(rows)] == [5]
