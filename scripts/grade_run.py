import argparse
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lectureprep import config, testset
from lectureprep.harness import grade, judge
from lectureprep.models import adapter
from lectureprep.records import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grade a run: the word rule for numbers, formulas and yes/no keys; "
        "a judge model, never the one that answered, for free text."
    )
    parser.add_argument("run", type=Path, help="run folder under runs/")
    parser.add_argument(
        "--judge-provider",
        default="deepseek",
        choices=["deepseek", "google", "openai", "anthropic"],
    )
    parser.add_argument("--judge", help="judge model id; default: the provider's pinned id")
    parser.add_argument("--workers", type=int, default=1, help="answers judged at once")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--refresh-keys",
        action="store_true",
        help="take each answer key again from the test set before grading",
    )
    args = parser.parse_args()

    args.judge = args.judge or config.MODEL_IDS[args.judge_provider]
    path = args.run / "results.jsonl"
    rows = read_jsonl(path)
    graded_by = {row["model_id"] for row in rows}
    if args.judge in graded_by:
        raise SystemExit(f"{args.judge} answered this run, so it cannot judge it")
    if args.refresh_keys:
        # A key corrected after the run was made: the stored answers stand, only the grading
        # changes, and the key they were first graded against stays on the row.
        records = testset.load()
        changed = 0
        for row in rows:
            record = records.get(row["item_id"])
            if record and record["answer"] != row["answer_key"]:
                row.setdefault("answer_key_before", row["answer_key"])
                row["answer_key"] = record["answer"]
                changed += 1
        print(f"{changed} answers get a corrected key")
    todo = [row for row in rows if judge.needs_judge(row["answer_key"])]
    print(f"{len(rows)} answers; {len(todo)} free-text keys go to {args.judge}")
    if args.dry_run:
        return

    provider = adapter(args.judge_provider)
    client = provider.client()
    spent, hits = 0.0, 0
    lock = threading.Lock()
    judged_ids = {id(row) for row in todo}
    for row in rows:
        row["word_match"] = grade.correct(row["answer"], row["answer_key"])
        if id(row) not in judged_ids:
            row["judge_verdict"] = None
            row["grader_model"] = None
            row["grade_mode"] = "normalized"
            row["correct"] = row["word_match"]

    def work(row: dict) -> None:
        nonlocal spent, hits
        result = judge.verdict(
            provider.complete, client, row["question"], row["answer_key"], row["answer"], args.judge
        )
        with lock:
            row["judge_verdict"] = result["verdict"]
            row["grader_model"] = args.judge
            row["grade_mode"] = "judge"
            row["correct"] = result["verdict"] == "same"
            spent += 0 if result["cache_hit"] else result["usage"]["usd"]
            hits += result["cache_hit"]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo))
    write_jsonl(path, rows)
    manifest = json.loads((args.run / "manifest.json").read_text())
    manifest["judge"] = {"model_id": args.judge, "usd": round(spent, 4), "judged": len(todo)}
    (args.run / "manifest.json").write_text(json.dumps(manifest, indent=1))

    agree = sum(1 for r in todo if r["word_match"] == r["correct"])
    print(f"judge spent ${spent:.3f} ({hits} cached)")
    print(f"agrees with the word rule on {agree} of {len(todo)}")
    for r in todo:
        if r["word_match"] != r["correct"]:
            where = f"{r['item_id']} {r['condition']}"
            got = grade.first_line(r["answer"])[:60]
            print(f"  {where} word={r['word_match']} judge={r['judge_verdict']}")
            print(f"      {got!r} vs {r['answer_key'][:50]!r}")
    conditions = sorted({r["condition"] for r in rows})
    print(f"\n{'type':13s}" + "".join(f"{c:>6s}" for c in conditions))
    for kind, ctype in sorted({(r["kind"], r["content_type"]) for r in rows}):
        label = "check" if kind == "speech_check" else ctype
        cells = []
        for c in conditions:
            cell = [
                r
                for r in rows
                if r["condition"] == c and (r["kind"], r["content_type"]) == (kind, ctype)
            ]
            cells.append(f"{sum(r['correct'] for r in cell)}/{len(cell)}")
        print(f"{label:13s}" + "".join(f"{v:>6s}" for v in cells))
    print("verdicts:", dict(Counter(r["judge_verdict"] for r in todo)))


if __name__ == "__main__":
    main()
