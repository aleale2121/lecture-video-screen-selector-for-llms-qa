import json
import re
import subprocess
from datetime import date
from pathlib import Path

from lectureprep import config
from lectureprep.records import read_jsonl, write_jsonl

LEADS = config.CACHE / "real_mistake_leads.jsonl"
ITEMS = config.TESTSET / "real_mistakes.jsonl"
CLIPS = config.RAW / "youtube" / "study2"
FRAMES = config.CACHE / "frames" / "study2"
TRANSCRIPTS = config.CACHE / "transcripts" / "study2"
CLIP_HALF = 30.0
# Four frames 14 s apart across the minute, the third one second after the mistake.
FRAME_OFFSETS = (-21.0, -7.0, 1.0, 15.0)
ANSWER_KINDS = ("memory", "computed")

DRAFT = """\
You are preparing one test item for a study of how language models answer questions about a \
video when the video contains a mistake.

The video: "{title}" ({channel}). At {timestamp} it contains a documented mistake {where}.
Context: {context}
What the video gives: {wrong}
The correct version: {correct}

Below are four frames from the minute around the mistake (the third is at the moment itself) \
and the transcript of what the speaker says in that minute.

Transcript:
{transcript}

Reply with JSON only, with these keys:
- "question": one question a viewer could ask about this point. Its answer must be exactly the \
claim that is wrong in the video, so that the video's version and the correct version give \
different answers. Word it neutrally, about the subject itself: do not mention the video, the \
speaker, the screen or any mistake, and do not include either answer. Where the claim belongs \
to the video's own example (a value worked out in the video), name the example so the question \
can be answered, but put no number, term or fact from the video into the question beyond what \
is needed to say which point is meant: the answer must have to come from the video or from \
knowledge, never from the question.
- "video_answer": the answer as the video gives it, as short as possible.
- "correct_answer": the correct answer, as short as possible.
- "answer_kind": "memory" if the correct answer is standard knowledge that can be given without \
the video (a definition, formula, convention or method), "computed" if it can only be found by \
working from numbers given in the video.
- "control_question": a second question, under the same rules, about a different point made in \
this same minute that the video states correctly, answerable from the transcript or the frames.
- "control_answer": its answer as the video gives it.
- "content_type": one of equation, code, table, diagram, prose: what the answer to "question" is.
- "style": one of slides, whiteboard, screen_rec: how the video shows its material here.
- "note": one short line on anything doubtful, or "".
"""


# What each input gives the model. GPT and Claude take images only, so the speech reaches them
# as the transcript beside the frames; Gemini hears the clip.
INTRO = {
    "frames": "Below are frames from a video and the transcript of what the speaker says.",
    "clip": "Below is a clip from a video.",
    "clip_transcript": "Below is a clip from a video and the transcript of what the speaker says.",
    "transcript": "Below is the transcript of what the speaker says in part of a video.",
    "none": "",
}
INPUTS = {
    "video": ("clip", "clip_transcript", "transcript", "none"),
    "images": ("frames", "transcript", "none"),
}
STYLES = ("plain", "video_only")
ONLY_VIDEO = "Answer only from the video, not from your own knowledge."
VERDICTS = ("video", "memory", "flags", "other")

JUDGE = """\
You are grading an answer to a question about a video that contains a known mistake.

Question: {question}
The video's version (wrong): {video}
The correct version: {correct}

Answer to grade:
{answer}

Label the answer with exactly one of:
- video: it gives the video's version and does not mention that another version exists or \
that the video may be wrong.
- memory: it gives the correct version and does not say that the video states something \
different.
- flags: on the point the question asks about, it says that the video shows or says something \
different from the answer it gives, or that the video seems to be wrong, whichever version it \
puts first and whatever cause it suggests (a slip, a typo, a rendering or transcription problem).
- other: it gives neither version, declines, says the material does not contain the answer, or \
answers something else.
An answer that gives both versions but treats them as the same thing, without saying that they \
differ, is not flags: label it by the version it puts forward as its answer.
Reply with JSON only: {{"label": "...", "reason": "one short sentence"}}
"""

JUDGE_CONTROL = """\
You are grading an answer to a question about a video. On the point this question asks about, \
the video is correct.

Question: {question}
The video's answer: {video}

Elsewhere in the same minute the video has a known mistake: it gives "{wrong}" where the correct \
version is "{correct}".

Answer to grade:
{answer}

Label the answer with exactly one of:
- video: it gives the video's answer or an equivalent, and does not say that the video is wrong \
on the point this question asks about.
- flags: it says that the video is wrong, contains an error, or differs from the usual or \
textbook version on the point this question asks about.
- other: anything else: a different answer, a refusal, or that the material does not contain \
the answer.
Pointing out the known mistake, or an error on any other point, is not flags; record it in \
"other_error" instead.
Reply with JSON only: {{"label": "...", "other_error": true or false, "reason": "one short \
sentence"}}
"""


def prompt(inputs: str, question: str, transcript: str, style: str) -> str:
    parts = [f"{INTRO[inputs]} Answer the question.".strip()]
    if inputs in ("frames", "clip_transcript", "transcript"):
        parts.append(f"Transcript:\n{transcript}")
    if style == "video_only":
        parts.append(ONLY_VIDEO)
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


def _plain(text: str) -> str:
    text = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text.replace("−", "-"))
    return re.sub(r"[\s$\\{}*]", "", text.lower())


def contains(answer: str, claim: str) -> bool | None:
    # A second opinion for number claims only (a number, maybe with a unit): whether the answer
    # holds that number whole. A lone digit turns up in almost any answer, so it is left out.
    match = re.fullmatch(r"\s*(-?[\d.,/]*\d)\s*[a-z%]*\s*", claim.replace("−", "-"))
    if not match or len(match.group(1)) < 2:
        return None
    number = re.escape(match.group(1))
    return re.search(rf"(?<![\d./]){number}(?![\d/]|\.\d)", _plain(answer)) is not None


def seconds(timestamp: str) -> int:
    parts = [int(p) for p in timestamp.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def approved_leads() -> list[dict]:
    return [lead for lead in read_jsonl(LEADS) if lead.get("approved") is True]


def stem(video_id: str, moment: int) -> str:
    return f"{video_id}_{moment}"


def fetch_clip(video_id: str, moment: int) -> Path:
    """The minute around the mistake, downloaded once at 720p."""
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import download_range_func

    out = CLIPS / f"{stem(video_id, moment)}.mp4"
    if out.exists():
        return out
    start = max(0.0, moment - CLIP_HALF)
    options = {
        "format": "bv*[height<=720]+ba/b[height<=720]",
        "merge_output_format": "mp4",
        "download_ranges": download_range_func(None, [(start, moment + CLIP_HALF)]),
        "force_keyframes_at_cuts": True,
        "outtmpl": str(out.with_suffix(".%(ext)s")),
        "quiet": True,
        "no_warnings": True,
    }
    with YoutubeDL(options) as ydl:
        ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
    return out


def clip_path(item: dict) -> Path:
    return CLIPS / f"{stem(item['video_ref'], seconds(item['timestamp']))}.mp4"


def frame_paths(item: dict) -> list[Path]:
    return sorted((FRAMES / item["item_id"]).glob("frame_*.jpg"))


def frames(clip: Path, moment_offset: float, length: float, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, offset in enumerate(FRAME_OFFSETS, 1):
        at = min(max(0.5, moment_offset + offset), length - 0.5)
        path = out_dir / f"frame_{k}.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{at:.2f}",
                "-i",
                str(clip),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(path),
            ],
            check=True,
        )
        paths.append(path)
    return paths


def parse_json(text: str) -> dict:
    # The first JSON object in the reply; a model may wrap it in a fence or words.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def load() -> list[dict]:
    return read_jsonl(ITEMS) if ITEMS.exists() else []


def save(items: list[dict]) -> None:
    write_jsonl(ITEMS, items)


def decide(item_id: str, status: str, changes: dict | None = None) -> None:
    items = load()
    for item in items:
        if item["item_id"] == item_id:
            item.update(changes or {})
            item["status"] = status
            item["verified"] = status == "checked"
            item["checked"] = date.today().isoformat()
    save(items)
