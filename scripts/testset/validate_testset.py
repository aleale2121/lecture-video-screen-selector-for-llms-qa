import argparse
import sys
from pathlib import Path

from lectureprep import config, testset
from lectureprep.records import read_jsonl, validate_mistake, validate_question


def check(path: Path, validate) -> tuple[list[dict], int]:
    records = read_jsonl(path)
    bad = 0
    for record in records:
        problems = validate(record)
        if problems:
            bad += 1
            print(f"{record.get('item_id', '?')}: " + "; ".join(problems))
    print(f"{path.name}: {len(records)} records, {bad} with problems")
    return records, bad


def main() -> int:
    argparse.ArgumentParser(description="Check every file of the test set.").parse_args()
    questions, bad = check(testset.STUDY1, validate_question)
    _, bad_mistakes = check(config.TESTSET / "real_mistakes.jsonl", validate_mistake)
    ids = {q["item_id"] for q in questions}
    unknown = 0
    for path in sorted(testset.SETS.glob("*.txt")):
        listed = path.read_text().split()
        missing = [i for i in listed if i not in ids]
        unknown += len(missing)
        print(f"{path.name}: {len(listed)} ids, {len(missing)} not in the test set")
    return 1 if bad or bad_mistakes or unknown else 0


if __name__ == "__main__":
    sys.exit(main())
