import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from lectureprep.datasets.m3av import is_typeset
from lectureprep.harness import cache

_DOLLARS = re.compile(r"\$[^$]+\$")


def is_formula(line: str) -> bool:
    return bool(_DOLLARS.search(line)) or is_typeset(line)


PROMPT = """\
You are reading one screen from a lecture video for a reader who cannot see it. Transcribe \
every piece of text on it, one line per visual line, in reading order; write every formula \
in LaTeX between $ signs exactly as shown; keep the labels of a figure, chart or table as \
separate lines; transcribe handwriting as text. Then say whether the screen has a figure or \
chart (a plot, photo or picture), a diagram (boxes, arrows or a flow), handwriting, and how \
confident you are that your reading is complete and correct, from 0 to 1. Reply with JSON \
only: {"lines": ["..."], "figure": true|false, "diagram": true|false, "handwriting": \
true|false, "confidence": 0.0}"""


@dataclass
class Reading:
    lines: list[str] = field(default_factory=list)
    figure: bool = False
    diagram: bool = False
    handwriting: bool = False
    confidence: float = 0.0
    usage: dict = field(default_factory=dict)
    cache_hit: bool = False

    @property
    def latex(self) -> list[str]:
        return [line for line in self.lines if is_formula(line)]


def parse(text: str) -> Reading:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return Reading(confidence=0.0)
    lines = [str(x).strip() for x in data.get("lines", []) if str(x).strip()]
    try:
        confidence = min(1.0, max(0.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    return Reading(
        lines=lines,
        figure=bool(data.get("figure", False)),
        diagram=bool(data.get("diagram", False)),
        handwriting=bool(data.get("handwriting", False)),
        confidence=confidence,
    )


def plain(text: str) -> Reading:
    # A reader that only transcribes gives no flags and no confidence; zero confidence sends
    # every such screen on to the image model, which is where figures get described.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return Reading(lines=lines, confidence=0.0)


def read(complete, client, frame: Path, model: str, as_text: bool = False) -> Reading:
    if as_text:
        text, usage, hit = cache.call(complete, client, "transcribe", [frame], model)
        reading = plain(text)
        reading.usage, reading.cache_hit = usage, hit
        return reading
    # The confidence is the reader's own rating of its reading: small models carry no native
    # score, so this is the proxy Rule 1 uses.
    text, usage, hit = cache.call(complete, client, PROMPT, [frame], model)
    reading = parse(text)
    reading.usage, reading.cache_hit = usage, hit
    return reading
