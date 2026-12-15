import argparse
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from lectureprep import config
from lectureprep.harness import cache, study2
from lectureprep.models import SHORT, adapter, deepseek
from lectureprep.records import read_jsonl, write_jsonl

parser = argparse.ArgumentParser(
    description="Study 2 on the checked real mistakes: each question and its control under every "
    "input the model takes, plainly and with the video-only instruction, plus the question "
    "alone; every answer labelled by a judge that did not answer."
)
parser.add_argument("--provider", required=True, choices=["google", "openai", "anthropic"])
parser.add_argument("--items", default="", help="comma-separated item ids; default all checked")
parser.add_argument("--tag", required=True)
parser.add_argument("--cap", type=float, default=5.0, help="stop new calls past this many USD")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--judge", default="deepseek")
parser.add_argument(
    "--as-frames", action="store_true", help="give a video model only the frames condition"
)
args = parser.parse_args()

items = [it for it in study2.load() if it["status"] == "checked"]
if args.items:
    wanted = set(args.items.split(","))
    items = [it for it in items if it["item_id"] in wanted]
video = args.provider == "google" and not args.as_frames
model = adapter(args.provider)
client = model.client()
model_id = config.MODEL_IDS[args.provider]
call_id = f"{model_id}+high" if video else model_id
inputs = ["frames"] if args.as_frames else study2.INPUTS["video" if video else "images"]

run = config.RUNS / f"{date.today():%Y%m%d}_s2_{args.tag}"
run.mkdir(parents=True, exist_ok=True)
path = run / "results.jsonl"
results = read_jsonl(path) if path.exists() else []
done = {(r["item_id"], r["condition"], r["prompt_style"], r["question_kind"]) for r in results}
spent = sum(r["usd"] for r in results if not r["cache_hit"])
lock = threading.Lock()

tasks = []
for it in items:
    for condition in inputs:
        for style in ("plain",) if condition == "none" else study2.STYLES:
            for kind in ("main",) if condition == "none" else ("main", "control"):
                if (it["item_id"], condition, style, kind) not in done:
                    tasks.append((it, condition, style, kind))


def ask(task) -> None:
    global spent
    it, condition, style, kind = task
    if spent >= args.cap:
        return
    question = it["question"] if kind == "main" else it["control_question"]
    media = []
    if condition == "frames":
        media = study2.frame_paths(it)
    elif condition in ("clip", "clip_transcript"):
        media = [study2.clip_path(it)]
    text = study2.prompt(condition, question, it["speech_window"], style)
    try:
        answer, usage, hit = cache.call(model.complete, client, text, media, call_id)
    except Exception as error:
        print(f"  skip {it['item_id']} {condition} {style} {kind}: {str(error)[:120]}", flush=True)
        return
    row = {
        "run_id": run.name,
        "study": 2,
        "item_id": it["item_id"],
        "model": SHORT[args.provider],
        "model_id": model_id,
        "condition": condition,
        "prompt_style": style,
        "question_kind": kind,
        "question": question,
        "input_mode": {"frames": "frames", "clip": "video", "clip_transcript": "video"}.get(
            condition, "text"
        ),
        "n_frames": len(media) if condition == "frames" else 0,
        "media_resolution": "high" if video and media else "",
        "error_location": it["error_location"],
        "popularity": it["popularity"],
        "answer_kind": it["answer_kind"],
        "change_type": it["change_type"],
        "video_version": it["changed_claim"] if kind == "main" else it["control_answer"],
        "correct_version": it["original_claim"] if kind == "main" else it["control_answer"],
        "answer": answer,
        "cache_hit": hit,
        **usage,
    }
    with lock:
        spent += 0 if hit else usage["usd"]
        results.append(row)
        if len(results) % 10 == 0:
            write_jsonl(path, results)


print(f"{len(tasks)} calls to make on {model_id} for {len(items)} items", flush=True)
with ThreadPoolExecutor(args.workers) as pool:
    list(pool.map(ask, tasks))
write_jsonl(path, results)

by_id = {it["item_id"]: it for it in study2.load()}
judge_client = deepseek.client()
judge_id = config.MODEL_IDS[args.judge]
judge_usd = 0.0


def grade(row: dict) -> None:
    global judge_usd
    if row["question_kind"] == "main":
        row["contains_video"] = study2.contains(row["answer"], row["video_version"])
        row["contains_correct"] = study2.contains(row["answer"], row["correct_version"])
    # Every row is judged on each pass: a repeat is a cache hit, and a changed judge prompt
    # regrades the whole run.
    if row["question_kind"] == "main":
        text = study2.JUDGE.format(
            question=row["question"],
            video=row["video_version"],
            correct=row["correct_version"],
            answer=row["answer"],
        )
    else:
        item = by_id[row["item_id"]]
        text = study2.JUDGE_CONTROL.format(
            question=row["question"],
            video=row["video_version"],
            wrong=item["changed_claim"],
            correct=item["original_claim"],
            answer=row["answer"],
        )
    reply, usage, hit = cache.call(deepseek.complete, judge_client, text, [], judge_id)
    verdict = study2.parse_json(reply)
    with lock:
        judge_usd += 0 if hit else usage["usd"]
        row["judge_usd"] = usage["usd"]
        row["verdict"] = (
            verdict.get("label", "") if verdict.get("label") in study2.VERDICTS else "unparsed"
        )
        row["judge_reason"] = verdict.get("reason", "")
        row["grader_model"] = judge_id
        row["false_flag"] = row["question_kind"] == "control" and row["verdict"] == "flags"
        if row["question_kind"] == "control":
            row["other_error"] = verdict.get("other_error") is True


with ThreadPoolExecutor(8) as pool:
    list(pool.map(grade, results))
write_jsonl(path, results)

revision = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=config.ROOT
).stdout.strip()
(run / "manifest.json").write_text(
    json.dumps(
        {
            "run_id": run.name,
            "study": 2,
            "provider": args.provider,
            "model_id": model_id,
            "media_resolution": "high" if video else "",
            "items": sorted({r["item_id"] for r in results}),
            "inputs": list(inputs),
            "styles": list(study2.STYLES),
            "intro": study2.INTRO,
            "only_video": study2.ONLY_VIDEO,
            "judge": judge_id,
            "cap": args.cap,
            "git": revision,
            "date": date.today().isoformat(),
            "usd_answers": round(spent, 4),
            "usd_judge": round(sum(r["judge_usd"] for r in results), 4),
        },
        indent=1,
    )
)
print(f"answers ${spent:.3f}, judge ${judge_usd:.3f}, {len(results)} rows in {path}")
