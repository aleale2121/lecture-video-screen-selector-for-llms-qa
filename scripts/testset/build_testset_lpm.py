import argparse
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from lectureprep import config
from lectureprep.datasets.lpm import FRAMES, READ, SERIES, VIDEOS, lecture_video, words
from lectureprep.datasets.m3av import content_tokens, guess_content_type, screen_type, tokens
from lectureprep.harness import cache
from lectureprep.media import clip
from lectureprep.media.download import download_video
from lectureprep.models import deepseek
from lectureprep.records import read_jsonl, to_timestamp, write_jsonl
from lectureprep.testset import cleaning, drafting


def read_slide(client, image: Path) -> tuple[list[str], float]:
    text, usage, hit = cache.call(
        deepseek.complete, client, READ, [image], config.MODEL_IDS["deepseek"]
    )
    try:
        data = json.loads(text)
        lines = [str(line).strip() for line in data.get("lines", []) if str(line).strip()]
    except json.JSONDecodeError:
        lines = []
    return lines, 0.0 if hit else usage["usd"]


def process_slide(client, lecture_id, video, total, segments, spoken, i, margin):
    start = segments[i]
    end = segments[i + 1] if i + 1 < len(segments) else total
    # The last segment can start within a second of the end, so the cut stays inside.
    mid = min((start + end) / 2, total - 2)
    out_dir = FRAMES / lecture_id / f"{i:03d}"
    frames = sorted(out_dir.glob("frame_*.jpg"))
    if not frames:
        try:
            frames = clip.sample_frames(video, mid, mid + 1, every=1, out_dir=out_dir)
        except subprocess.CalledProcessError:
            frames = []
    if not frames:
        return None, 0.0
    lines, spent = read_slide(client, frames[0])
    near = [(s, e, w) for s, e, w in spoken if e >= start - margin and s <= end + margin]
    said = {t for _, _, w in near for t in tokens(w)}
    shown_only, types = [], []
    for line in lines:
        content = content_tokens(line)
        if content and not any(t in said for t in content):
            shown_only.append(line)
            types.append(guess_content_type(line))
    if not shown_only:
        return None, spent
    usable = cleaning.usable_lines(shown_only, types)
    if not usable:
        return None, spent
    usable_types = [types[shown_only.index(line)] for line in usable]
    candidate = {
        "lecture_id": lecture_id,
        "source": "MLP",
        "screen_index": i,
        "n_screens": len(segments),
        "screen_image": str(frames[0].relative_to(config.ROOT)),
        "screen_start": start,
        "screen_end": end,
        "timestamp": to_timestamp(mid),
        "content_type_guess": screen_type(usable_types, False, False),
        "slide_text": lines,
        "shown_only": shown_only,
        "shown_only_types": types,
        "usable_lines": usable,
        "target_lines": usable,
        "speech_window": " ".join(w for _, _, w in near),
    }
    verdict = drafting.draft(
        client, candidate, config.MODEL_IDS["deepseek"], frames[0], kind="shown_only"
    )
    spent += 0 if verdict["cache_hit"] else verdict["usd"]
    return {**candidate, **{f"judge_{k}": v for k, v in verdict.items()}}, spent


def run_lecture(client, lec: str, results: list[dict], args) -> float:
    folder = SERIES / lec
    lecture_id = f"MLP-ml1-{lec}"
    video_id, url = lecture_video(folder)
    try:
        video = download_video(url, VIDEOS, max_height=480)
    except Exception as error:  # noqa: BLE001
        # YouTube refuses some downloads now and then; the lecture is skipped, not the run.
        print(f"{lecture_id}: video not available ({type(error).__name__}), skipped")
        return 0.0
    total = clip.duration(video)
    segments = [float(x) for x in (folder / "segments.txt").read_text().split()]
    spoken = words(folder, video_id)
    print(f"{lecture_id}: {len(segments)} slides, {total / 60:.0f} min", flush=True)
    results[:] = [r for r in results if r["lecture_id"] != lecture_id]
    spent = [0.0]
    lock = Lock()

    def work(i: int) -> None:
        record, usd = process_slide(
            client, lecture_id, video, total, segments, spoken, i, args.margin
        )
        with lock:
            spent[0] += usd
            if record:
                results.append(record)
                write_jsonl(args.out, results)
                print(
                    f"  slide {i + 1:3d} {record['judge_verdict']:6s} "
                    f"{record.get('judge_content_type', ''):9s} "
                    f"{record['judge_question'][:70]}",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, range(len(segments))))
    results.sort(key=lambda r: (r["lecture_id"], r["screen_index"]))
    write_jsonl(args.out, results)
    return spent[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shown-only candidates from the LPM machine-learning course: read each slide, "
        "compare it with the speech, and draft a question."
    )
    parser.add_argument("--lectures", nargs="*", help="default: every lecture not in the output")
    parser.add_argument("--margin", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=8, help="slides read at once")
    parser.add_argument("--out", type=Path, default=config.CACHE / "lpm_candidates.jsonl")
    args = parser.parse_args()

    results = list(read_jsonl(args.out)) if args.out.exists() else []
    done = {r["lecture_id"] for r in results}
    lectures = args.lectures or sorted(
        f.name for f in SERIES.iterdir() if f.is_dir() and f"MLP-ml1-{f.name}" not in done
    )
    client = deepseek.client()
    spent = sum(run_lecture(client, lec, results, args) for lec in lectures)
    worth = [r for r in results if r["judge_verdict"] != "no"]
    print(f"\nspent ${spent:.2f}; screens with a usable shown-only line: {len(results)}")
    print("worth asking by DeepSeek's type:", dict(Counter(r["judge_content_type"] for r in worth)))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
