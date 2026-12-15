from lectureprep.testset.layout import figure_like, table_like


def box(x: float, y: float, text: str, w: float = 80, h: float = 24) -> dict:
    return {"points": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], "transcription": text}


def test_plain_slide_text_is_neither():
    lines = [
        box(100, 100 + 40 * i, "a long line of ordinary slide text here", w=700) for i in range(9)
    ]
    assert not figure_like(lines, 1280)
    assert not table_like(lines, 1280)


def test_scattered_short_labels_are_a_figure():
    spots = [
        (90, 80),
        (900, 120),
        (400, 300),
        (1100, 420),
        (200, 520),
        (700, 610),
        (560, 90),
        (1000, 640),
    ]
    labels = [box(x, y, "Key") for x, y in spots]
    assert figure_like(labels, 1280)
    assert not table_like(labels, 1280)


def test_grid_of_cells_is_a_table():
    cells = [box(100 + 250 * col, 100 + 50 * row, "0.61") for row in range(4) for col in range(4)]
    assert table_like(cells, 1280)


def test_three_rows_of_captions_are_not_a_table():
    captions = [
        box(40 + 240 * col, 30 + 250 * row, "Snap Turn") for row in range(3) for col in range(5)
    ]
    assert not table_like(captions, 1280)


def test_rows_of_uneven_length_are_not_a_table():
    rows = [3, 6, 4, 8, 5, 7]
    cells = [
        box(60 + 140 * col, 80 + 60 * row, "Item") for row, n in enumerate(rows) for col in range(n)
    ]
    assert not table_like(cells, 1280)
