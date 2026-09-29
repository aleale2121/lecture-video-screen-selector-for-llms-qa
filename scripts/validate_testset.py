import argparse
import sys
from pathlib import Path

from lectureprep.records import read_jsonl, validate


def main() -> int:
    parser = argparse.ArgumentParser(description="Check every record in a test-set JSONL file.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--study", choices=["study1", "study2"], help="defaults from the file name")
    args = parser.parse_args()

    study2_names = ("study2", "real_mistakes")
    study = args.study or ("study2" if any(n in args.path.name for n in study2_names) else "study1")
    records = read_jsonl(args.path)
    bad = 0
    for record in records:
        problems = validate(record, study)
        if problems:
            bad += 1
            print(f"{record.get('item_id', '?')}: " + "; ".join(problems))
    print(f"{len(records)} records, {bad} with problems, checked with the {study} rules")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
