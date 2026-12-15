import argparse
import json
import random
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from lectureprep import config, testset
from lectureprep.datasets import lectures as catalogue
from lectureprep.datasets import m3av
from lectureprep.harness import cache, conditions, grade
from lectureprep.media import clip
from lectureprep.media.download import download_video, youtube_id
from lectureprep.models import SHORT, adapter
from lectureprep.records import read_jsonl, to_timestamp, write_jsonl

TYPES = ("equation", "table", "diagram", "prose")
FRAMES = config.CACHE / "frames"
CLIPS = config.CACHE / "clips"
VIDEO_MODELS = {"google"}


def clips_for(
    video: Path, start: float, end: float, max_sec: float, key: str, height: int = 480
) -> dict[str, Path]:
    # The clip is the screen's interval, at most max_sec around its middle, at 480p by default
    # so a minute of video stays a few megabytes.
    total = clip.duration(video)
    if end - start > max_sec:
        mid = (start + end) / 2
        start, end = mid - max_sec / 2, mid + max_sec / 2
    start, end = max(0.0, start), min(end, total - 0.5)
    # A last slide can be timed at the video's very end; the clip is then its final second.
    start = min(start, end - 1.0)
    out = {}
    for name, mute in (("silent", True), ("sound", False)):
        size = "" if height == 480 else f"_{height}"
        path = CLIPS / f"{key}_{name}{size}.mp4"
        if not path.exists():
            clip.cut_clip(video, start, end, path, mute=mute, height=height)
        out[name] = path
    return out


def pick_items(per_type: int, checks: int, seed: int, per_lecture: int) -> list[dict]:
    # A random draw: the same number per type, at most a few from one lecture, the three
    # collections taking turns, and a fixed seed so the draw can be repeated.
    chosen = testset.items()
    rng = random.Random(seed)
    rng.shuffle(chosen)
    quota = {t: per_type for t in TYPES}
    quota["speech_check"] = checks
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in chosen:
        by_source[r["source"]].append(r)
    queues = [by_source[s] for s in sorted(by_source)]
    taken: Counter = Counter()
    items = []
    while any(queues) and any(quota.values()):
        for queue in queues:
            while queue:
                r = queue.pop()
                slot = "speech_check" if r["kind"] == "speech_check" else r["content_type"]
                if quota.get(slot, 0) > 0 and taken[r["lecture_id"]] < per_lecture:
                    quota[slot] -= 1
                    taken[r["lecture_id"]] += 1
                    items.append(r)
                    break
    return sorted(items, key=lambda r: (r["lecture_id"], r["screen_index"]))


def transcript_window(lecture: m3av.Lecture, start: float, end: float, minutes: float) -> str:
    margin = minutes * 60
    lines = [
        f"[{to_timestamp(s.start)}] {s.written}"
        for s in lecture.speech
        if s.end >= start - margin and s.start <= end + margin
    ]
    return "\n".join(lines)


def frames_for(video: Path, start: float, end: float, n: int, key: str) -> list[Path]:
    out_dir = FRAMES / key
    existing = sorted(out_dir.glob("frame_*.jpg"))
    if existing:
        return existing[:n]
    # A screen's end can sit past the video's last frame (the MLP timings come from the
    # speech), and ffmpeg fails on a cut that starts there.
    end = min(end, clip.duration(video) - 1.0)
    start = min(start, end - 1.0)
    length = max(end - start, 1.0)
    return clip.sample_frames(video, start, end, every=length / n, out_dir=out_dir)[:n]


def call_with_retries(complete, client, built: dict, model: str, tries: int = 4):
    for attempt in range(tries):
        try:
            return cache.call(complete, client, built["prompt"], built["images"], model)
        except Exception:  # noqa: BLE001
            if attempt == tries - 1:
                raise
            time.sleep(10 * (attempt + 1))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Study 1 on one model: the same questions under each input condition. "
        "Without --items or --all, a small random draw for a trial."
    )
    parser.add_argument("--per-type", type=int, default=2)
    parser.add_argument("--checks", type=int, default=2, help="check questions to include")
    parser.add_argument(
        "--per-lecture", type=int, default=3, help="most questions from one lecture"
    )
    parser.add_argument("--seed", type=int, default=28, help="seed of the random draw")
    parser.add_argument("--conditions", nargs="*", default=list(conditions.CONDITIONS))
    parser.add_argument("--frames", type=int, default=4, help="frames per clip")
    parser.add_argument("--clip-sec", type=float, default=60.0, help="longest clip, video models")
    parser.add_argument("--clip-height", type=int, default=480, help="clip height in pixels")
    parser.add_argument(
        "--as-frames", action="store_true", help="give a video model frames, not the clip"
    )
    parser.add_argument(
        "--wrong-in", type=Path, help="ask only what this graded run answered wrong"
    )
    parser.add_argument(
        "--window-min", type=float, default=5.0, help="transcript minutes each side"
    )
    parser.add_argument("--provider", default="openai", choices=sorted(SHORT))
    parser.add_argument("--model", help="model id; default: the provider's pinned id")
    parser.add_argument(
        "--items", type=Path, help=f"file of item ids, e.g. {testset.COMPARISON.name}"
    )
    parser.add_argument("--all", action="store_true", help="every question of the test set")
    parser.add_argument("--workers", type=int, default=1, help="items answered at once")
    parser.add_argument("--cap", type=float, help="stop starting items past this many dollars")
    parser.add_argument("--tag", default="trial")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.model = args.model or config.MODEL_IDS[args.provider]
    if args.all or args.items:
        items = testset.items(args.items)
    else:
        items = pick_items(args.per_type, args.checks, args.seed, args.per_lecture)
    lectures = {r["lecture_id"] for r in items}
    by_source = Counter(r["source"] for r in items)
    print(
        f"{len(items)} items from {len(lectures)} lectures "
        f"({', '.join(f'{k} {v}' for k, v in sorted(by_source.items()))}), "
        f"{len(args.conditions)} conditions, seed {args.seed}"
    )
    if not (args.all or args.items):
        for r in items:
            where = f"{r['lecture_id']} #{r['screen_index']}"
            print(f"  {where:16s} {r['kind']:12s} {r['content_type']:9s} {r['question'][:70]}")
    calls = len(items) * len(args.conditions)
    print(f"about {calls} calls; rough cost ${calls * 0.012:.2f} at {args.frames} frames each")
    if args.dry_run:
        return

    provider = adapter(args.provider)
    client = provider.client()
    run_id = f"{date.today():%Y%m%d}_s1_{args.tag}"
    run_dir = config.RUNS / run_id
    # A run resumes: answers already in its results file are kept, so a crash or a cap costs
    # nothing twice, and a second pass can add conditions.
    results = read_jsonl(run_dir / "results.jsonl") if (run_dir / "results.jsonl").exists() else []
    done = {(x["item_id"], x["condition"]) for x in results}
    spent = sum(x["usd"] for x in results if not x["cache_hit"])
    lock = threading.Lock()
    loaded: dict[str, m3av.Lecture] = {}
    locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
    needs_video = any(conditions.CONDITIONS[c]["clip"] for c in args.conditions)
    video_model = args.provider in VIDEO_MODELS and not args.as_frames
    wrong = None
    if args.wrong_in:
        wrong = {
            (x["item_id"], x["condition"])
            for x in read_jsonl(args.wrong_in / "results.jsonl")
            if x["judge_verdict"] != "same"
        }

    def work(r: dict) -> None:
        nonlocal spent
        key = r["item_id"]
        todo = [c for c in args.conditions if (key, c) not in done]
        if wrong is not None:
            todo = [c for c in todo if (key, c) in wrong]
        if not todo or (args.cap is not None and spent >= args.cap):
            return
        with locks[r["lecture_id"]]:
            lecture = loaded.setdefault(r["lecture_id"], catalogue.load(r["lecture_id"]))
            screen = lecture.screens[r["screen_index"]]
            frames: list[Path] = []
            clips: dict[str, Path] = {}
            if needs_video:
                try:
                    video = download_video(
                        lecture.youtube_url, catalogue.video_dir(r["lecture_id"])
                    )
                except Exception as error:  # noqa: BLE001
                    print(f"  skip {r['lecture_id']}: video not available ({type(error).__name__})")
                    return
                try:
                    if video_model:
                        clips = clips_for(
                            video, screen.start, screen.end, args.clip_sec, key, args.clip_height
                        )
                    else:
                        frames = frames_for(video, screen.start, screen.end, args.frames, key)
                except Exception as error:  # noqa: BLE001
                    print(f"  skip {key}: no frames ({type(error).__name__})", flush=True)
                    return
        transcript = transcript_window(lecture, screen.start, screen.end, args.window_min)
        slide_text = "\n".join(screen.lines)
        for condition in todo:
            built = conditions.build(
                condition, r["question"], transcript, slide_text, frames, video_model, clips
            )
            try:
                answer, usage, hit = call_with_retries(provider.complete, client, built, args.model)
            except Exception as error:  # noqa: BLE001
                # A dropped connection must not end a run of thousands; the item is skipped
                # and a rerun picks it up, since the finished calls are cached.
                print(f"  skip {key} {condition}: {type(error).__name__}", flush=True)
                continue
            ok = grade.correct(answer, r["answer"])
            row = {
                "run_id": run_id,
                "study": 1,
                "item_id": key,
                "lecture_id": r["lecture_id"],
                "screen_index": r["screen_index"],
                "kind": r["kind"],
                "content_type": r["content_type"],
                "model": SHORT[args.provider],
                "model_id": args.model,
                "condition": condition,
                "input_mode": built["input_mode"],
                "n_frames": built["n_frames"],
                "sound_sent": built["sound_sent"],
                "video_ref": youtube_id(lecture.youtube_url),
                "timestamp": to_timestamp(screen.start),
                "question": r["question"],
                "answer_key": r["answer"],
                "answer": answer,
                "correct": ok,
                "grade_mode": "normalized",
                "needs_screen": grade.probe(answer) if condition == "c0" else None,
                "cache_hit": hit,
                **usage,
            }
            with lock:
                spent += 0 if hit else usage["usd"]
                results.append(row)
                done.add((key, condition))
                if len(results) % 20 == 0:
                    write_jsonl(run_dir / "results.jsonl", results)
                mark = "ok " if ok else "   "
                first = answer.splitlines()[0][:60] if answer else ""
                print(f"  {key:16s} {condition} {mark} {first!r}  ${spent:.2f}", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, items))
    finally:
        results.sort(key=lambda x: (x["lecture_id"], x["screen_index"], x["condition"]))
        write_jsonl(run_dir / "results.jsonl", results)
    write_jsonl(run_dir / "results.jsonl", results)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "model_id": args.model,
                "provider": args.provider,
                "items_file": str(args.items) if args.items else None,
                "conditions": args.conditions,
                "frames": args.frames,
                "clip_sec": args.clip_sec if video_model else None,
                "clip_height": args.clip_height if video_model else None,
                "wrong_in": str(args.wrong_in) if args.wrong_in else None,
                "window_min": args.window_min,
                "items": len({x["item_id"] for x in results}),
                "date": date.today().isoformat(),
                "usd": round(spent, 4),
            },
            indent=1,
        )
    )
    print(f"\nspent ${spent:.2f}; results in {run_dir}")

    print(f"\n{'type':13s}" + "".join(f"{c:>6s}" for c in args.conditions))
    kinds = sorted({(x["kind"], x["content_type"]) for x in results})
    for kind, ctype in kinds:
        label = "check" if kind == "speech_check" else ctype
        row = []
        for condition in args.conditions:
            cell = [
                x
                for x in results
                if x["condition"] == condition and (x["kind"], x["content_type"]) == (kind, ctype)
            ]
            row.append(f"{sum(x['correct'] for x in cell)}/{len(cell)}")
        print(f"{label:13s}" + "".join(f"{v:>6s}" for v in row))
    probes = Counter(x["needs_screen"] for x in results if x["condition"] == "c0")
    print("c0 probe, would need the screen:", dict(probes))


if __name__ == "__main__":
    main()
