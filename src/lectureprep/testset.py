from pathlib import Path

from lectureprep import config
from lectureprep.records import read_jsonl

STUDY1 = config.TESTSET / "study1.jsonl"
SETS = config.TESTSET / "sets"
# The questions all three models answered in Study 1, and the ones on the lectures held out
# from selector training, which Study 3 uses.
COMPARISON = SETS / "comparison_875.txt"
STUDY3 = SETS / "study3_415.txt"


def load(path: Path = STUDY1) -> dict[str, dict]:
    return {r["item_id"]: r for r in read_jsonl(path)}


def items(ids: Path | None = None) -> list[dict]:
    records = load()
    wanted = ids.read_text().split() if ids else list(records)
    chosen = [records[i] for i in wanted]
    return sorted(chosen, key=lambda r: (r["lecture_id"], r["screen_index"]))
