import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from lectureprep import answer, config, prepare, testset
from lectureprep import lectures as catalogue
from lectureprep.harness import cache, grade, prompts
from lectureprep.media import clip
from lectureprep.media.download import youtube_id
from lectureprep.models import SHORT, adapter
from lectureprep.records import read_jsonl, to_timestamp, write_jsonl
from lectureprep.transcribe import Segment, write_segments

# What the model is given for a question. All but the first two use Study 1's instruction
# word for word, so only the material differs from Study 1.
METHODS = {
    "wrapper": "the answer stage: prepared transcript, timestamps in the answer, Rule 2",
    "wrapper_norule2": "the answer stage without Rule 2",
    "transcript_s1": "the spoken lines of the window",
    "kept_frames_s1": "the spoken lines and the selected screens as images",
    "wrapper_s1": "the prepared transcript: the selected screens converted to text",
    "clip_window": "the window as one clip with its sound, for a model that takes video",
}
WINDOW_CLIPS = config.CACHE / "clips_window"


def dataset_transcript(lecture_id: str, lecture) -> None:
    # The dataset's typed speech stands in for creator captions, so the wrapper's transcriber
    # is not re-run on an hour of audio per lecture; the source says so on every line.
    path = config.TRANSCRIPTS / f"{lecture_id}.jsonl"
    if not path.exists():
        segments = [Segment(s.start, s.end, s.written) for s in lecture.speech]
        write_segments(path, segments, "dataset")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Study 3: the questions on the held-out lectures, answered from the "
        "wrapper's material. Methods: " + "; ".join(f"{k}: {v}" for k, v in METHODS.items())
    )
    parser.add_argument("--items-file", type=Path, default=testset.STUDY3, help="item ids")
    parser.add_argument("--methods", nargs="*", default=["kept_frames_s1"], choices=METHODS)
    parser.add_argument("--provider", default="deepseek", help="answering model")
    parser.add_argument("--reader", default="deepseek")
    parser.add_argument("--vision", default="deepseek")
    parser.add_argument("--window-min", type=float, default=config.WRAPPER["window_min"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", default="s3")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--selector", action="store_true", help="prepare with the screen selector")
    parser.add_argument("--quarters", action="store_true", help="reader also gets the quarters")
    parser.add_argument("--video-dir", type=Path, help="folder of other copies of the videos")
    parser.add_argument("--lectures", type=Path, help="file of lecture ids to keep, one per line")
    parser.add_argument("--cap", type=float, help="dollars after which no new answer starts")
    parser.add_argument("--items", nargs="*", help="item ids to keep, e.g. NIH-13F57_13")
    args = parser.parse_args()

    items = testset.items(args.items_file)
    if args.lectures:
        keep = set(args.lectures.read_text().split())
        items = [r for r in items if r["lecture_id"] in keep]
    if args.items:
        items = [r for r in items if r["item_id"] in args.items]
    lecture_ids = sorted({r["lecture_id"] for r in items})
    print(f"{len(items)} items from {len(lecture_ids)} lectures; methods {args.methods}")
    if args.dry_run:
        return
    run_id = f"{date.today():%Y%m%d}_s3_{args.tag}"
    run_dir = config.RUNS / run_id
    results_path = run_dir / "results.jsonl"
    results = read_jsonl(results_path) if results_path.exists() else []
    done = {(x["item_id"], x["condition"]) for x in results}

    loaded = {lid: catalogue.load(lid) for lid in lecture_ids}
    # A lecture prepared with the selector ("-selb") is kept apart from the same lecture
    # without it, and so is one prepared with the quarters or with another reader.
    # Other copies of the videos, a sharper download for one, may cover only some lectures.
    other = {}
    for lid in lecture_ids:
        name = f"{youtube_id(loaded[lid].youtube_url)}.mp4"
        if args.video_dir and (args.video_dir / name).exists():
            other[lid] = args.video_dir / name
    suffixes = {
        lid: ("-selb" if args.selector else "")
        + ("q" if args.quarters else "")
        + (f"-{args.video_dir.name}" if lid in other else "")
        + (f"-{args.reader}" if args.reader != "deepseek" else "")
        for lid in lecture_ids
    }
    prep_cost = {}
    if any(m != "clip_window" for m in args.methods):
        for lid in lecture_ids:
            lecture = loaded[lid]
            dataset_transcript(lid + suffixes[lid], lecture)
            source = str(other[lid]) if lid in other else lecture.youtube_url
            try:
                _, summary = prepare.prepare(
                    source, "slides", lid + suffixes[lid], args.reader, args.vision,
                    use_selector=args.selector, quarters=args.quarters, workers=args.workers,
                    log=lambda *_: None,
                )  # fmt: skip
            except Exception as error:
                print(f"could not prepare {lid}: {str(error)[:200]}", flush=True)
                items = [r for r in items if r["lecture_id"] != lid]
                continue
            prep_cost[lid] = {
                k: summary[k] for k in ("n_screens", "n_vision_calls", "usd", "seconds")
            }
            print(
                f"prepared {lid}: {summary['n_screens']} screens, "
                f"{summary['n_vision_calls']} described, ${summary['usd']:.2f}",
                flush=True,
            )

    model = adapter(args.provider)
    client = model.client()
    model_id = config.MODEL_IDS[args.provider]
    lock = threading.Lock()

    def row(r: dict, method: str, text: str, usage: dict, hit: bool, extra: dict) -> dict:
        lecture = loaded[r["lecture_id"]]
        screen = lecture.screens[r["screen_index"]]
        return {
            "run_id": run_id,
            "study": 3,
            "item_id": r["item_id"],
            "lecture_id": r["lecture_id"],
            "screen_index": r["screen_index"],
            "kind": r["kind"],
            "content_type": r["content_type"],
            "model": SHORT[args.provider],
            "model_id": model_id,
            "condition": method,
            "video_ref": youtube_id(lecture.youtube_url),
            "timestamp": to_timestamp(screen.start),
            "question": r["question"],
            "answer_key": r["answer"],
            "answer": text,
            "correct": grade.correct(text, r["answer"]),
            "grade_mode": "normalized",
            "cache_hit": hit,
            **usage,
            **extra,
        }

    def work(r: dict) -> None:
        lecture = loaded[r["lecture_id"]]
        screen = lecture.screens[r["screen_index"]]
        key = r["item_id"]
        for method in args.methods:
            if (key, method) in done:
                continue
            if method in ("wrapper", "wrapper_norule2"):
                out = answer.answer(
                    r["lecture_id"] + suffixes[r["lecture_id"]],
                    r["question"],
                    screen.start,
                    args.provider,
                    rule2_on=method == "wrapper",
                    window_min=args.window_min,
                    log=lambda *_: None,
                )
                usage = {
                    "tokens_in": out["cost"]["draft"]["tokens_in"]
                    + out["cost"]["rule2"]["tokens_in"],
                    "tokens_out": out["cost"]["draft"]["tokens_out"]
                    + out["cost"]["rule2"]["tokens_out"],
                    "usd": out["cost"]["usd"],
                    "seconds": out["cost"]["seconds"],
                }
                extra = {
                    "input_mode": "prepared",
                    "n_frames": 0,
                    "lines_read": out["lines_read"],
                    "rule2_fired": out["rule2_fired"],
                    "rule2_claims": [c["text"] for c in out["claims"]],
                    "rule2_calls": out["cost"]["rule2"]["calls"],
                }
                new = row(r, method, out["answer"], usage, out["cost"]["draft"]["cache_hit"], extra)
            elif method in ("wrapper_s1", "transcript_s1"):
                lines, _ = prepare.load(r["lecture_id"] + suffixes[r["lecture_id"]])
                if method == "transcript_s1":
                    lines = [x for x in lines if x.kind == "speech"]
                chosen, _ = answer.select(lines, "question", screen.start, args.window_min)
                prompt = "\n".join([
                    prompts.ANSWER,
                    "Lecture record around the moment; each line says whether it was spoken, "
                    f"shown on the screen, or describes the screen:\n{answer.render(chosen)}\n",
                    f"Question: {r['question']}\nAnswer:",
                ])  # fmt: skip
                text, usage, hit = cache.call(model.complete, client, prompt, [], model_id)
                mode = "prepared" if method == "wrapper_s1" else "text"
                extra = {"input_mode": mode, "n_frames": 0, "lines_read": len(chosen)}
                new = row(r, method, text, usage, hit, extra)
            elif method == "kept_frames_s1":
                # The window of wrapper_s1 with each selected screen as an image, not as text.
                prepared = r["lecture_id"] + suffixes[r["lecture_id"]]
                lines, _ = prepare.load(prepared)
                chosen, _ = answer.select(lines, "question", screen.start, args.window_min)
                shown = {}
                for x in chosen:
                    if x.kind != "speech":
                        shown.setdefault(x.screen_id, x.t_start)
                frames = [
                    config.SCREENS / prepared / f"{sid.rsplit('_', 1)[1]}.jpg" for sid in shown
                ]
                times = ", ".join(to_timestamp(t) for t in shown.values())
                speech = [x for x in chosen if x.kind == "speech"]
                prompt = "\n".join([
                    prompts.ANSWER,
                    f"Lecture transcript around the moment:\n{answer.render(speech)}\n",
                    f"The {len(frames)} screens shown in that time are attached in order, "
                    f"starting at: {times}\n",
                    f"Question: {r['question']}\nAnswer:",
                ])  # fmt: skip
                text, usage, hit = cache.call(model.complete, client, prompt, frames, model_id)
                extra = {"input_mode": "frames", "n_frames": len(frames), "lines_read": len(speech)}
                new = row(r, method, text, usage, hit, extra)
            else:
                # The window of kept_frames_s1 as one clip with its sound; only Gemini takes it.
                video = (
                    catalogue.video_dir(r["lecture_id"]) / f"{youtube_id(lecture.youtube_url)}.mp4"
                )
                margin = args.window_min * 60
                start = max(0.0, screen.start - margin)
                end = min(screen.start + margin, clip.duration(video) - 1.0)
                path = WINDOW_CLIPS / f"{key}.mp4"
                if not path.exists():
                    clip.cut_clip(video, start, end, path, height=480)
                prompt = (
                    f"A clip of the {(end - start) / 60:.0f} minutes of the lecture around the "
                    "moment is attached, with its sound.\n\n"
                )
                prompt += prompts.build(r["question"], None, None, probe=False)
                text, usage, hit = cache.call(model.complete, client, prompt, [path], model_id)
                extra = {"input_mode": "video", "n_frames": 0, "lines_read": 0, "sound_sent": True}
                new = row(r, method, text, usage, hit, extra)
            with lock:
                results.append(new)
                done.add((key, method))
                write_jsonl(results_path, results)
                mark = "ok " if new["correct"] else "   "
                first = new["answer"].splitlines()[0][:60] if new["answer"] else ""
                print(f"  {key:16s} {method:15s} {mark} {first!r}", flush=True)

    def guarded(r: dict) -> None:
        # One failed call or a spent cap must not end the run; it resumes from the results file.
        spent = sum(x["usd"] for x in results if not x["cache_hit"])
        if args.cap is not None and spent >= args.cap:
            return
        try:
            work(r)
        except Exception as error:
            print(f"  skipped {r['item_id']}: {str(error)[:200]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(guarded, items))
    results.sort(key=lambda x: (x["lecture_id"], x["screen_index"], x["condition"]))
    write_jsonl(results_path, results)
    spent = sum(x["usd"] for x in results if not x["cache_hit"])
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "study": 3,
                "model_id": model_id,
                "provider": args.provider,
                "items_file": str(args.items_file),
                "methods": args.methods,
                "window_min": args.window_min,
                "items": len(items),
                "selector": args.selector,
                "quarters": args.quarters,
                "video_dir": str(args.video_dir) if args.video_dir else None,
                "date": date.today().isoformat(),
                "usd": round(spent, 4),
                "prep": prep_cost,
                "prep_usd": round(sum(p["usd"] for p in prep_cost.values()), 4),
                "reader": config.MODEL_IDS[args.reader],
                "vision": config.MODEL_IDS[args.vision],
            },
            indent=1,
        )
    )
    prep_total = sum(p["usd"] for p in prep_cost.values())
    print(f"\nspent ${spent:.2f} answering, ${prep_total:.2f} preparing")
    print(f"{'type':13s}" + "".join(f"{m:>16s}" for m in args.methods))
    for kind, ctype in sorted({(x["kind"], x["content_type"]) for x in results}):
        label = "check" if kind == "speech_check" else ctype
        cells = []
        for m in args.methods:
            cell = [
                x
                for x in results
                if x["condition"] == m and (x["kind"], x["content_type"]) == (kind, ctype)
            ]
            cells.append(f"{sum(x['correct'] for x in cell)}/{len(cell)}")
        print(f"{label:13s}" + "".join(f"{c:>16s}" for c in cells))
    per = {}
    for m in args.methods:
        rows = [x for x in results if x["condition"] == m]
        per[m] = round(sum(x["usd"] for x in rows) / max(1, len(rows)), 4)
    print("by method, mean $ per answer:", per)
    print(f"-> {run_dir}")


if __name__ == "__main__":
    main()
