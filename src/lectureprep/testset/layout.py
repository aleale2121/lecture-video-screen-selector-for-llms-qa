from collections import Counter
from statistics import median, pstdev

Bounds = tuple[float, float, float, float]


def _bounds(box: dict) -> Bounds:
    xs = [point[0] for point in box["points"]]
    ys = [point[1] for point in box["points"]]
    return min(xs), min(ys), max(xs), max(ys)


def figure_like(boxes: list[dict], width: float) -> bool:
    # A figure's labels are many, short and scattered. Slide text is a few long lines at one margin.
    if len(boxes) < 8:
        return False
    short = sum(1 for box in boxes if len(box["transcription"].split()) <= 2)
    centers = [(x0 + x1) / 2 for x0, _, x1, _ in map(_bounds, boxes)]
    return short / len(boxes) >= 0.6 and pstdev(centers) / width >= 0.15


def _aligned_columns(rows: list[list[float]], tolerance: float, min_rows: int) -> int:
    columns: list[list[float]] = []
    for xs in rows:
        hit = set()
        for x in xs:
            match = next(
                (i for i, column in enumerate(columns) if abs(column[0] - x) <= tolerance), None
            )
            if match is None:
                columns.append([x, 0])
                match = len(columns) - 1
            hit.add(match)
        for i in hit:
            columns[i][1] += 1
    return sum(1 for _, rows_hit in columns if rows_hit >= min_rows)


def table_like(boxes: list[dict], width: float) -> bool:
    # Four or more rows with the same number of cells, lined up in three or more columns.
    # Fewer rows, or rows of uneven length, are what diagram labels and UI panels look like.
    if len(boxes) < 12:
        return False
    bounds = sorted(map(_bounds, boxes), key=lambda b: (b[1] + b[3]) / 2)
    height = median(y1 - y0 for _, y0, _, y1 in bounds)
    rows: list[list[Bounds]] = []
    last_y = None
    for bound in bounds:
        y = (bound[1] + bound[3]) / 2
        if last_y is not None and abs(y - last_y) <= 0.6 * height:
            rows[-1].append(bound)
        else:
            rows.append([bound])
        last_y = y
    wide = [row for row in rows if len(row) >= 3]
    if not wide:
        return False
    cells = Counter(len(row) for row in wide).most_common(1)[0][0]
    full = [row for row in wide if len(row) == cells]
    if len(full) < 4:
        return False
    tolerance = 0.02 * width
    lefts = _aligned_columns([[b[0] for b in row] for row in full], tolerance, 4)
    centers = _aligned_columns([[(b[0] + b[2]) / 2 for b in row] for row in full], tolerance, 4)
    return max(lefts, centers) >= 3
