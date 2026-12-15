import argparse
from collections import Counter
from pathlib import Path

from lectureprep import config
from lectureprep.records import read_jsonl, write_jsonl
from lectureprep.testset.cleaning import clean_candidates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep the screens a question can be asked about, without repeats or builds."
    )
    parser.add_argument("--src", type=Path, default=config.CACHE / "shown_only_candidates.jsonl")
    parser.add_argument(
        "--out", type=Path, default=config.CACHE / "shown_only_candidates_clean.jsonl"
    )
    args = parser.parse_args()

    raw = read_jsonl(args.src)
    clean = clean_candidates(raw)
    write_jsonl(args.out, clean)

    merged = sum(len(c["build_screens"]) for c in clean)
    emptied = len(raw) - len(clean) - merged
    print(f"candidates: {len(raw)} -> {len(clean)}")
    print(f"  {merged} merged as slide builds")
    print(f"  {emptied} dropped: a title or closing slide, or nothing on it to ask about")
    usable = sum(len(c["usable_lines"]) for c in clean)
    print(f"usable lines (formula, code, table row or full statement): {usable:,}")
    raw_lines = sum(len(c["shown_only"]) for c in raw)
    clean_lines = sum(len(c["shown_only"]) for c in clean)
    print(f"shown-only lines: {raw_lines} -> {clean_lines}")
    before = Counter(c["content_type_guess"] for c in raw)
    after = Counter(c["content_type_guess"] for c in clean)
    for kind in ("equation", "code", "table", "diagram", "prose"):
        print(f"  {kind}: {before[kind]} -> {after[kind]}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
