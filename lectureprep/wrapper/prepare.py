import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from lectureprep import config
from lectureprep.media.download import download_video, youtube_id
from lectureprep.models import adapter
from lectureprep.records import PreparedLine, read_jsonl, write_jsonl
from lectureprep.wrapper.merge import merge
from lectureprep.wrapper.rules import rule1
from lectureprep.wrapper.screens import detect, reader, vision
from lectureprep.wrapper.transcribe import Segment, read_segments, transcribe, write_segments


def lecture_id_for(video: str) -> str:
    try:
        return youtube_id(video)
    except ValueError:
        return Path(video).stem


def find_video(url: str) -> Path:
    # A video fetched for the studies is reused rather than downloaded twice.
    name = f"{youtube_id(url)}.mp4"
    for folder in sorted((config.RAW / "youtube").glob("*")):
        if (folder / name).exists():
            return folder / name
    return download_video(url, config.RAW / "youtube" / "wrapper")


def speech_around(speech: list[Segment], start: float, end: float, margin: float) -> str:
    return " ".join(s.text for s in speech if s.end >= start - margin and s.start <= end + margin)


def _add(total: dict, usage: dict, hit: bool) -> None:
    total["calls"] += 1
    total["cache_hits"] += hit
    for key in ("tokens_in", "tokens_out"):
        total[key] += usage.get(key, 0)
    total["usd"] += 0 if hit else usage.get("usd", 0.0)
    total["seconds"] += 0 if hit else usage.get("seconds", 0.0)


def prepare(
    video: str,
    style: str = "slides",
    lecture_id: str | None = None,
    reader_provider: str = "deepseek",
    vision_provider: str = "deepseek",
    whisper_model: str = "small",
    reasons: tuple[str, ...] | None = None,
    use_selector: bool = False,
    to_text: bool = True,
    force: bool = False,
    workers: int = 4,
    log=print,
) -> tuple[list[PreparedLine], dict]:
    # Once per video: transcribe, find the screens and select them. With to_text each selected
    # screen is also read, described where Rule 1 sends it on, and merged in with the term fix;
    # without it no model is called and the selected frames are the output.
    started = time.time()
    lecture_id = lecture_id or lecture_id_for(video)
    out = config.PREPARED / f"{lecture_id}.jsonl"
    summary_path = config.PREPARED / f"{lecture_id}.summary.json"
    if out.exists() and summary_path.exists() and not force:
        summary = json.loads(summary_path.read_text())
        # A video prepared without the text step is prepared again when the text is asked for.
        if summary.get("text_step", True) or not to_text:
            return [PreparedLine(**r) for r in read_jsonl(out)], summary

    url = video if video.startswith("http") else None
    path = find_video(url) if url else Path(video)
    zero = {
        "calls": 0,
        "cache_hits": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "usd": 0.0,
        "seconds": 0.0,
    }
    costs = {name: dict(zero) for name in ("reader", "vision")}

    transcript_path = config.TRANSCRIPTS / f"{lecture_id}.jsonl"
    if transcript_path.exists() and not force:
        speech = read_segments(transcript_path)
        source = json.loads(transcript_path.read_text().splitlines()[0]).get("source", "captions")
    else:
        t0 = time.time()
        speech, source = transcribe(path, url, whisper_model)
        write_segments(transcript_path, speech, source)
        log(f"transcript: {len(speech)} segments from {source} in {time.time() - t0:.0f} s")

    t0 = time.time()
    detect_params = None
    if use_selector:
        from lectureprep.wrapper.screens.selector import DETECTOR_PARAMS

        detect_params = DETECTOR_PARAMS
    shots = detect.detect(path, style, config.SCREENS / lecture_id, detect_params)
    detect_seconds = time.time() - t0
    log(f"screens: {len(shots)} found ({style} rule) in {detect_seconds:.0f} s")
    selector_decisions = None
    if use_selector:
        from lectureprep.wrapper.screens.selector import Selector

        shots, selector_decisions = Selector().filter(shots)
        log(f"selector: kept {len(shots)} of {len(selector_decisions)} screens")
        # The selected frames are also put in a folder of their own, to be looked at.
        selected = config.SCREENS / lecture_id / "selected"
        shutil.rmtree(selected, ignore_errors=True)
        selected.mkdir(parents=True)
        for shot in shots:
            shutil.copy(shot.frame, selected / shot.frame.name)

    margin = config.WRAPPER["speech_margin_sec"]
    lock = threading.Lock()
    if to_text:
        read_model = adapter(reader_provider)
        read_client = read_model.client()
        see_model = adapter(vision_provider)
        see_client = see_model.client() if vision_provider != reader_provider else read_client

    def process(shot: detect.Shot) -> dict:
        # Screens are independent, so several are read at once; the reader thinks for a while.
        reading = reader.read(
            read_model.complete, read_client, shot.frame, config.MODEL_IDS[reader_provider],
            as_text=getattr(read_model, "PLAIN_TEXT", False),
        )  # fmt: skip
        said = speech_around(speech, shot.start, shot.end, margin)
        fired, reason = rule1.decide(reading, said, reasons)
        description, usage, hit = "", {}, False
        if fired:
            description, usage, hit = vision.describe(
                see_model.complete, see_client, shot.frame, reading.lines,
                config.MODEL_IDS[vision_provider],
            )  # fmt: skip
        with lock:
            _add(costs["reader"], reading.usage, reading.cache_hit)
            if fired:
                _add(costs["vision"], usage, hit)
            mark = f"-> image model ({reason})" if fired else "kept"
            log(f"  screen {shot.index:3d} {shot.start:7.0f}s {len(reading.lines):3d} lines "
                f"conf {reading.confidence:.2f} {mark}")  # fmt: skip
        return {
            "index": shot.index,
            "start": shot.start,
            "end": shot.end,
            "lines": reading.lines,
            "reading": reading,
            "fired": fired,
            "reason": reason,
            "description": description,
        }

    if to_text:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            screens = list(pool.map(process, shots))
    else:
        screens = [
            {"index": s.index, "start": s.start, "end": s.end, "lines": [], "fired": False,
             "reason": "none", "description": ""}
            for s in shots
        ]  # fmt: skip

    lines = merge(lecture_id, speech, source, screens, margin)
    write_jsonl(out, [asdict(line) for line in lines])
    summary = {
        "lecture_id": lecture_id,
        "video": str(path),
        "style": style,
        "transcript_source": source,
        "n_speech": len(speech),
        "n_screens": len(shots),
        "screens": [
            {"index": s.index, "start": s.start, "end": s.end, "frame": str(s.frame)}
            for s in shots
        ],
        "text_step": to_text,
        "selector": None if selector_decisions is None else {
            "candidates": len(selector_decisions),
            "kept": len(shots),
            "decisions": selector_decisions,
        },
        "n_vision_calls": sum(1 for s in screens if s["fired"]),
        "rule1_reasons": {
            r: sum(1 for s in screens if s["reason"] == r)
            for r in (*config.WRAPPER["rule1_reasons"], "none")
        },
        "term_fixes": sum(1 for line in lines if line.term_fix),
        "tokens_in": sum(c["tokens_in"] for c in costs.values()),
        "tokens_out": sum(c["tokens_out"] for c in costs.values()),
        "usd": round(sum(c["usd"] for c in costs.values()), 4),
        "seconds": round(time.time() - started, 1),
        "by_component": {
            "transcriber": {"source": source, "usd": 0.0},
            "detector": {"seconds": round(detect_seconds, 1), "usd": 0.0},
            **{k: {**v, "usd": round(v["usd"], 4)} for k, v in costs.items()},
        },
        "models": {
            "reader": config.MODEL_IDS[reader_provider],
            "vision": config.MODEL_IDS[vision_provider],
        } if to_text else {},
        "parameters": {**{k: v for k, v in {**config.WRAPPER, **(detect_params or {})}.items()
                          if k != "rule1_reasons"}},
        "prepared": str(out),
    }  # fmt: skip
    summary_path.write_text(json.dumps(summary, indent=1))
    return lines, summary


def load(lecture_id: str) -> tuple[list[PreparedLine], dict]:
    out = config.PREPARED / f"{lecture_id}.jsonl"
    if not out.exists():
        raise FileNotFoundError(f"no prepared transcript for {lecture_id}; run prepare first")
    summary_path = config.PREPARED / f"{lecture_id}.summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    return [PreparedLine(**r) for r in read_jsonl(out)], summary
