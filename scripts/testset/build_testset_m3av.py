import argparse
import csv
from collections import Counter
from pathlib import Path

from lectureprep import config
from lectureprep.datasets import m3av
from lectureprep.records import write_jsonl


def write_styles(path: Path, lectures: list[m3av.Lecture]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lecture_id", "source", "style", "checked", "note"])
        for lecture in lectures:
            writer.writerow([lecture.lecture_id, lecture.source, "slides", "no", ""])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List what M3AV lectures show but never say, one candidate per screen."
    )
    parser.add_argument("--margin", type=float, default=30.0, help="seconds of speech on each side")
    parser.add_argument("--limit", type=int, default=0, help="only the first N lectures")
    parser.add_argument("--sources", nargs="+", default=list(m3av.LECTURE_SOURCES))
    parser.add_argument("--out", type=Path, default=config.CACHE / "shown_only_candidates.jsonl")
    parser.add_argument("--styles", type=Path, default=config.TESTSET / "lecture_styles.csv")
    parser.add_argument(
        "--speech-out", type=Path, default=config.CACHE / "speech_check_candidates.jsonl"
    )
    args = parser.parse_args()

    ids = m3av.lecture_ids(tuple(args.sources))[: args.limit or None]
    lectures = [m3av.load(lecture_id) for lecture_id in ids]
    candidates, spoken = [], []
    for lecture in lectures:
        candidates.extend(m3av.screen_candidates(lecture, args.margin))
        spoken.extend(m3av.speech_check_candidates(lecture, args.margin))
    write_jsonl(args.out, candidates)
    write_jsonl(args.speech_out, spoken)
    wrote_styles = not args.styles.exists()
    if wrote_styles:
        write_styles(args.styles, lectures)

    screens = sum(len(lecture.screens) for lecture in lectures)
    no_screens = [lecture.lecture_id for lecture in lectures if not lecture.screens]
    print(
        f"{len(lectures)} lectures, {screens} screens, {len(candidates)} candidates -> {args.out}"
    )
    shown = ", ".join(no_screens[:6]) + (" ..." if len(no_screens) > 6 else "")
    print(f"{len(no_screens)} lectures have no screens at all: {shown}")
    screens_by_source = Counter(lecture.source for lecture in lectures for _ in lecture.screens)
    print("\ncandidates by source, as a share of that source's screens:")
    for source, n in sorted(Counter(c["source"] for c in candidates).items()):
        print(
            f"  {source}: {n} of {screens_by_source[source]} ({n / screens_by_source[source]:.0%})"
        )
    print("\ncandidates by content type guess:")
    for kind, n in Counter(c["content_type_guess"] for c in candidates).most_common():
        print(f"  {kind}: {n}")
    lines = Counter(min(len(c["shown_only"]), 5) for c in candidates)
    print("\nshown-only lines per candidate (5 means 5 or more):", dict(sorted(lines.items())))
    print(f"\nscreens with a fully spoken line: {len(spoken)} -> {args.speech_out}")
    print(f"styles: {args.styles} {'written' if wrote_styles else 'kept as is'}")


if __name__ == "__main__":
    main()
