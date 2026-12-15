import json
import re
import time
from dataclasses import asdict
from pathlib import Path

from lectureprep import config
from lectureprep.datasets.m3av import content_tokens
from lectureprep.harness import cache
from lectureprep.models import adapter
from lectureprep.records import PreparedLine, from_timestamp, to_timestamp
from lectureprep.wrapper import prepare
from lectureprep.wrapper.rules import rule2

KINDS = ("question", "notes", "summary", "quiz", "companion")
_KIND_WORDS = {
    "notes": ("notes", "note"),
    "summary": ("summary", "summarize", "summarise"),
    "quiz": ("quiz", "questions to test", "practice questions"),
    "companion": ("companion", "study guide", "walkthrough"),
}

SYSTEM = """\
You are answering from a prepared record of one lecture video. Every line below has a \
timestamp and says whether it was spoken, shown on the screen, or is a description of the \
screen. Use only this record. After every specific claim, cite the timestamp of the line it \
comes from in square brackets, like [00:12:34]. If the record does not contain what is asked, \
say so plainly instead of guessing.
"""

SYSTEM_SCREENS = """\
You are answering from one lecture video. Below is its transcript, each line with a \
timestamp, and the screens selected from the video are attached as images in order of time. \
Use only this material. After every specific claim, cite the timestamp of the spoken line or \
of the screen it comes from in square brackets, like [00:12:34]. If the material does not \
contain what is asked, say so plainly instead of guessing.
"""

TASKS = {
    "question": "Answer the question below as directly as possible, with the timestamps.",
    "notes": "Write study notes for this lecture: the main points in order, each with its "
    "timestamp, formulas written out, and what each figure showed.",
    "summary": "Write a summary of this lecture in a few paragraphs, with the timestamp of "
    "each part.",
    "quiz": "Write ten quiz questions on this lecture with their answers, each answer with "
    "the timestamp where the lecture covers it.",
    "companion": "Write a companion track for this lecture: for each screen, one or two lines "
    "a listener who cannot see the screen would need, with its timestamp.",
}


def kind_of(request: str) -> str:
    low = request.lower().strip()
    for kind, words in _KIND_WORDS.items():
        if any(low == w or low.startswith(w + " ") or low.startswith(w + ":") for w in words):
            return kind
    if len(low.split()) <= 3 and any(w in low for words in _KIND_WORDS.values() for w in words):
        return next(k for k, ws in _KIND_WORDS.items() if any(w in low for w in ws))
    return "question"


def best_moment(lines: list[PreparedLine], request: str) -> float | None:
    # With no time given, the moment is where the record's words overlap the question most;
    # screen lines count double since a question about a shown thing names what was shown.
    want = set(content_tokens(request))
    if not want:
        return None
    best, best_score = None, 0.0
    for line in lines:
        got = set(content_tokens(line.text))
        score = len(want & got) * (2.0 if line.kind != "speech" else 1.0)
        if score > best_score:
            best, best_score = line, score
    return best.t_start if best else None


def select(
    lines: list[PreparedLine], kind: str, at: float | None, window_min: float
) -> tuple[list[PreparedLine], tuple[float, float] | None]:
    if kind != "question" or at is None:
        return lines, None
    margin = window_min * 60
    window = (max(0.0, at - margin), at + margin)
    return [x for x in lines if x.t_end >= window[0] and x.t_start <= window[1]], window


def render(lines: list[PreparedLine]) -> str:
    kinds = {"speech": "spoken", "screen": "shown", "screen_desc": "screen described"}
    return "\n".join(f"[{to_timestamp(x.t_start)}] {kinds[x.kind]}: {x.text}" for x in lines)


def build_prompt(kind: str, request: str, lines: list[PreparedLine]) -> str:
    task = TASKS[kind]
    ask = f"Question: {request}" if kind == "question" else f"Request: {request}"
    return f"{SYSTEM}\n{task}\n\nLecture record:\n{render(lines)}\n\n{ask}\n"


def screens_in(
    lines: list[PreparedLine], summary: dict, window: tuple[float, float] | None
) -> list[tuple[float, Path]]:
    # The selected screens shown in the window, as (start, frame), in order of time.
    if "screens" in summary:
        found = [(s["start"], s["end"], Path(s["frame"])) for s in summary["screens"]]
    else:
        # A summary written before the frames were listed: the screen lines name them.
        seen = {}
        for x in lines:
            if x.kind != "speech":
                seen.setdefault(x.screen_id, (x.t_start, x.t_end))
        found = [
            (a, b, config.SCREENS / sid.rsplit("_", 1)[0] / f"{sid.rsplit('_', 1)[1]}.jpg")
            for sid, (a, b) in seen.items()
        ]
    if window:
        found = [f for f in found if f[1] >= window[0] and f[0] <= window[1]]
    return [(start, frame) for start, _, frame in sorted(found)]


def build_screens_prompt(
    kind: str, request: str, speech: list[PreparedLine], starts: list[float]
) -> str:
    ask = f"Question: {request}" if kind == "question" else f"Request: {request}"
    times = ", ".join(to_timestamp(t) for t in starts)
    return (
        f"{SYSTEM_SCREENS}\n{TASKS[kind]}\n\nTranscript:\n{render(speech)}\n\n"
        f"The {len(starts)} screens are attached in order, starting at: {times}\n\n{ask}\n"
    )


def answer(
    lecture_id: str,
    request: str,
    at: str | float | None = None,
    provider: str = "deepseek",
    rule2_on: bool = True,
    window_min: float | None = None,
    log=print,
    use: str = "text",
) -> dict:
    # Per request: pick the lines and draft with timestamps. With use="screens" the model gets
    # the spoken lines and the selected screens as images; with use="text" it gets the prepared
    # transcript, and Rule 2 then checks each hard claim.
    started = time.time()
    lines, summary = prepare.load(lecture_id)
    if use == "text" and not summary.get("text_step", True):
        raise ValueError(
            f"{lecture_id} was prepared without the text step; "
            "prepare it with --to-text, or answer from the screens"
        )
    kind = kind_of(request)
    moment = from_timestamp(at) if isinstance(at, str) else at
    if kind == "question" and moment is None:
        moment = best_moment(lines, request)
    window_min = config.WRAPPER["window_min"] if window_min is None else window_min
    chosen, window = select(lines, kind, moment, window_min)
    model = adapter(provider)
    client = model.client()
    model_id = config.MODEL_IDS[provider]
    frames: list[Path] = []
    if use == "screens":
        shown = screens_in(lines, summary, window)
        frames = [frame for _, frame in shown]
        speech = [x for x in chosen if x.kind == "speech"]
        prompt = build_screens_prompt(kind, request, speech, [t for t, _ in shown])
        rule2_on = False
    else:
        prompt = build_prompt(kind, request, chosen)
    draft, usage, hit = cache.call(model.complete, client, prompt, frames, model_id)
    span = f", {to_timestamp(window[0])} to {to_timestamp(window[1])}" if window else ""
    seen = f", {len(frames)} screens attached" if use == "screens" else ""
    log(f"{kind}: {len(chosen)} of {len(lines)} lines read{span}{seen}")
    checked = rule2.apply(model.complete, client, model_id, request, draft, lines, on=rule2_on)
    result = {
        "lecture_id": lecture_id,
        "request": request,
        "kind": kind,
        "moment": to_timestamp(moment) if moment is not None else None,
        "window": [to_timestamp(w) for w in window] if window else None,
        "lines_read": len(chosen),
        "use": use,
        "n_frames": len(frames),
        "model_id": model_id,
        "draft": draft,
        "answer": checked.text,
        "rule2_on": rule2_on,
        "rule2_fired": checked.fired,
        "claims": [asdict(c) for c in checked.claims],
        "cost": {
            "draft": {**usage, "cache_hit": hit},
            "rule2": checked.usage,
            "usd": round((0 if hit else usage["usd"]) + checked.usage["usd"], 5),
            "seconds": round(time.time() - started, 1),
        },
    }
    notes = [c for c in checked.claims if c.outcome != "unchanged"]
    if notes:
        path = config.PREPARED / f"{lecture_id}.notes.jsonl"
        with path.open("a") as f:
            for c in notes:
                f.write(json.dumps({"request": request, **asdict(c)}, ensure_ascii=False) + "\n")
    return result


def timestamps_in(text: str) -> list[str]:
    return re.findall(r"\[(\d\d:\d\d:\d\d)\]", text)
