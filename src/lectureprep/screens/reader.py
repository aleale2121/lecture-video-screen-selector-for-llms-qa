import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from lectureprep.harness import cache
from lectureprep.m3av import is_typeset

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


QUARTERS = (
    "\nThe first picture is the whole screen. The next four are its quarters, enlarged and "
    "overlapping a little: top left, top right, bottom left, bottom right. Use them to read "
    "small symbols exactly; write each line once."
)


def quarters(frame: Path, share: float = 0.55, width: int = 1280) -> list[Path]:
    # A model gives a picture a fixed number of tokens whatever its size, too few for the
    # subscripts and small labels of a whole frame; each quarter, enlarged, gets as many again.
    from PIL import Image

    out = frame.parent / "quarters"
    paths = [out / f"{frame.stem}_{k}.jpg" for k in range(4)]
    if all(path.exists() for path in paths):
        return paths
    out.mkdir(exist_ok=True)
    with Image.open(frame) as picture:
        w, h = picture.size
        cw, ch = round(w * share), round(h * share)
        corners = [(0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch)]
        for path, (x, y) in zip(paths, corners, strict=True):
            box = (x, y, x + cw, y + ch)
            part = picture.crop(box).resize((width, int(width * h / w)), Image.LANCZOS)
            part.save(path, quality=92)
    return paths


def plain(text: str) -> Reading:
    # A reader that only transcribes gives no flags and no confidence; zero confidence sends
    # every such screen on to the image model, which is where figures get described.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return Reading(lines=lines, confidence=0.0)


def read(
    complete, client, frame: Path, model: str, with_quarters: bool = False, as_text: bool = False
) -> Reading:
    if as_text:
        text, usage, hit = cache.call(complete, client, "transcribe", [frame], model)
        reading = plain(text)
        reading.usage, reading.cache_hit = usage, hit
        return reading
    # The confidence is the reader's own rating of its reading: small models carry no native
    # score, so this is the proxy Rule 1 uses.
    prompt = PROMPT + QUARTERS if with_quarters else PROMPT
    pictures = [frame, *quarters(frame)] if with_quarters else [frame]
    text, usage, hit = cache.call(complete, client, prompt, pictures, model)
    reading = parse(text)
    reading.usage, reading.cache_hit = usage, hit
    return reading
