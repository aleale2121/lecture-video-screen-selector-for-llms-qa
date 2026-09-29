import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from lectureprep import config
from lectureprep.records import to_timestamp

ROOT = config.RAW / "m3av" / "dataset_v1.0_noaudio"

SOURCES = {
    "CHI": "CHI 2021 paper talks",
    "Ubi": "UbiComp 2020 talks",
    "NIH": "NIH lectures",
    "IPP": "NIH clinical research course",
    "MLS": "Oxford mathematics lectures",
}


@dataclass
class SpeechSegment:
    start: float
    end: float
    spoken: str
    written: str
    words: list[dict]


@dataclass
class Screen:
    image: Path
    start: float
    end: float
    ocr_text: str
    speech_text: str
    ocr_tool: str

    @property
    def lines(self) -> list[str]:
        return [line.strip() for line in self.ocr_text.splitlines() if line.strip()]


@dataclass
class Lecture:
    lecture_id: str
    source: str
    youtube_url: str
    speech: list[SpeechSegment]
    screens: list[Screen]

    @property
    def duration(self) -> float:
        return max((segment.end for segment in self.speech), default=0.0)


def lecture_ids() -> list[str]:
    return sorted(p.name for p in ROOT.iterdir() if p.is_dir())


def load(lecture_id: str) -> Lecture:
    folder = ROOT / lecture_id
    speech = []
    for entry in json.loads((folder / "speech" / "final+timestamps.json").read_text()):
        start_ms, end_ms = entry["timestr"].split("_")
        speech.append(
            SpeechSegment(
                int(start_ms) / 1000,
                int(end_ms) / 1000,
                entry["final_spoken"],
                entry["final_written"],
                entry["words_written"],
            )
        )
    screens = []
    seg_file = folder / "ocr" / "seg_speech_ocr.json"
    if seg_file.exists():
        for entry in json.loads(seg_file.read_text()):
            screens.append(
                Screen(
                    folder / "ocr" / "seg_imgs" / entry["name"],
                    float(entry["start"]),
                    float(entry["end"]),
                    entry["ocr_text"],
                    entry["speech_text"],
                    entry["check"].split("+")[0],
                )
            )
    url_files = list((folder / "raw").glob("*.ytbUrl"))
    url = url_files[0].read_text().strip() if url_files else ""
    return Lecture(lecture_id, lecture_id.split("-")[0], url, speech, screens)


_LATEX_WORDS = {
    "infty": "infinity",
    "lim": "limit",
    "int": "integral",
    "frac": "over",
    "sqrt": "root",
    "cdot": "times",
    "leq": "less",
    "geq": "greater",
    "neq": "not equal",
    "rightarrow": "to",
    "leftarrow": "gets",
    "nabla": "gradient",
    "sum": "sum",
    "prod": "product",
}
_STOPWORDS = set(
    """
    the and for with that this from are was were have has not but you all any can our its into
    than then will which what when where also there their these those such some more most very
    just over only each other about here how why who one two let use using used via per
    """.split()
)


_LATEX_STRUCTURE = set(
    """
    begin end array aligned left right mathrm mathbb mathbf mathcal text quad qquad hline widehat
    hat bar vec boldsymbol operatorname displaystyle cdots ldots dots
    """.split()
)


def tokens(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"\\(begin|end)\{[a-z*]+\}(\{[^}]*\})?", " ", text)
    text = re.sub(
        r"\\([a-z]+)",
        lambda m: (
            ""
            if m.group(1) in _LATEX_STRUCTURE
            else f" {_LATEX_WORDS.get(m.group(1), m.group(1))} "
        ),
        text,
    )
    text = re.sub(r"(?<=\d)[.,](?=\d)", "#", text)
    text = re.sub(r"[^a-z0-9#\s]", " ", text)
    return [t.replace("#", ".") for t in text.split()]


def content_tokens(text: str) -> list[str]:
    return [
        t
        for t in tokens(text)
        if any(c.isdigit() for c in t) or (len(t) >= 3 and t not in _STOPWORDS)
    ]


_LATEX = re.compile(r"\\[a-zA-Z]+")
_CODE = re.compile(
    r"^\s*(def|class|function)\s+\w+"
    r"|\bfrom\s+[\w.]+\s+import\b|^\s*\d*\s*import\s+[\w.]+\s*$"
    r"|^\s*(for|while|if|elif|else|try|except|return)\b.*[:{]\s*$"
    r"|==|!=|\+\+|=>|\.[a-z_]\w*\(|\w+\(.*\)\s*;\s*$"
)
_MATH_SYMBOL = re.compile(r"[∑∫√±×÷∂∞→←≤≥≠∇]")
_SUB_SUP = re.compile(r"\^|_[{a-z0-9]")
_OPERATOR = re.compile(
    r"[\w)\]]\s*[=<>]\s*[\w(\[]|[\w)\]] [+\-*/−·] [\w(\[]|[\d)\]]\s*[+\-*/−·]\s*[\d(\[]"
)
_FUNCTION = re.compile(r"\b[a-zA-Z]\(|\b(sin|cos|tan|log|exp|lim|argmax|argmin|sup|inf)\b")
_TABLE = re.compile(r"\|.*\||\t")


def guess_content_type(line: str) -> str:
    if _LATEX.search(line):
        return "equation"
    if _CODE.search(line):
        return "code"
    # One "=" or "-" is a label or a date range; a real formula shows two or more signs of math.
    score = min(2, len(_OPERATOR.findall(line)))
    score += sum(1 for signal in (_MATH_SYMBOL, _SUB_SUP, _FUNCTION) if signal.search(line))
    if score >= 2:
        return "equation"
    words = line.split()
    numeric = [w for w in words if re.search(r"\d", w)]
    if _TABLE.search(line) or (len(numeric) >= 4 and len(numeric) * 3 >= len(words) * 2):
        return "table"
    return "prose"


def speech_in_window(
    lecture: Lecture, start: float, end: float, margin: float
) -> list[SpeechSegment]:
    return [s for s in lecture.speech if s.end >= start - margin and s.start <= end + margin]


def boilerplate(lecture: Lecture) -> set[str]:
    # A line that recurs on many screens is a header, footer or page number, not content.
    counts: Counter[str] = Counter()
    for screen in lecture.screens:
        counts.update({" ".join(tokens(line)) for line in screen.lines})
    threshold = max(3, round(0.3 * len(lecture.screens)))
    return {key for key, n in counts.items() if n >= threshold}


_TYPE_PRIORITY = ("equation", "code", "table", "prose")


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(config.ROOT))
    except ValueError:
        return str(path)


def screen_candidates(lecture: Lecture, margin: float = 30.0) -> list[dict]:
    skip = boilerplate(lecture)
    candidates = []
    for index, screen in enumerate(lecture.screens):
        window = speech_in_window(lecture, screen.start, screen.end, margin)
        spoken: set[str] = set()
        for segment in window:
            spoken.update(tokens(segment.written))
            spoken.update(tokens(segment.spoken))
        shown_only, low_overlap, types = [], [], []
        for line in screen.lines:
            if " ".join(tokens(line)) in skip:
                continue
            content = content_tokens(line)
            if not content:
                continue
            overlap = sum(1 for t in content if t in spoken) / len(content)
            if overlap == 0:
                shown_only.append(line)
                types.append(guess_content_type(line))
            elif overlap < 0.5:
                low_overlap.append(line)
        if not shown_only:
            continue
        candidates.append(
            {
                "lecture_id": lecture.lecture_id,
                "source": lecture.source,
                "screen_index": index,
                "screen_image": _relative(screen.image),
                "screen_start": screen.start,
                "screen_end": screen.end,
                "timestamp": to_timestamp((screen.start + screen.end) / 2),
                "ocr_tool": screen.ocr_tool,
                "content_type_guess": next(t for t in _TYPE_PRIORITY if t in types),
                "slide_text": screen.lines,
                "shown_only": shown_only,
                "shown_only_types": types,
                "low_overlap": low_overlap,
                "speech_window": " ".join(s.written for s in window),
            }
        )
    return candidates
