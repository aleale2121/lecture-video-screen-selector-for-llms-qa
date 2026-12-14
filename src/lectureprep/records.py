import json
import re
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path

STYLES = ("slides", "whiteboard", "screen_rec")
CONTENT_TYPES = ("equation", "code", "table", "diagram", "prose")
QUESTION_KINDS = ("shown_only", "speech_check")
ERROR_LOCATIONS = ("speech", "slide", "transcript")


@dataclass
class Question:
    """One line of data/testset/study1.jsonl: a question about one screen of one lecture."""

    item_id: str
    lecture_id: str
    screen_index: int
    source: str
    kind: str
    content_type: str
    has_figure: bool
    target_lines: list[str]
    question: str
    answer: str


@dataclass
class Mistake:
    """One line of data/testset/real_mistakes.jsonl: a verified mistake in a lecture, with a
    question whose answer in the video is the mistaken claim."""

    item_id: str
    lecture_id: str
    source: str
    video_ref: str
    timestamp: str
    clip_start: float
    clip_end: float
    style: str
    speech_window: str
    slide_text: list[str]
    shown_only: list[str]
    content_type: str
    kind: str
    question: str
    answer_key: str
    grade_mode: str
    verified: bool = False
    notes: str = ""
    original_claim: str = ""
    changed_claim: str = ""
    change_type: str = ""
    error_location: str = ""
    real_mistake: bool = False
    popularity: str = ""
    altered_asset: str = ""
    errata_source: str = ""
    answer_kind: str = ""
    control_question: str = ""
    control_answer: str = ""


@dataclass
class PreparedLine:
    lecture_id: str
    t_start: float
    t_end: float
    kind: str
    text: str
    latex: str = ""
    screen_id: str = ""
    source: str = ""
    reader_conf: float | None = None
    rule1_fired: bool = False
    rule1_reason: str = "none"
    term_fix: dict | None = None


_TIMESTAMP = re.compile(r"^\d{2}:\d{2}:\d{2}$")


def _missing(record: dict, cls) -> list[str]:
    return [f"missing {f.name}" for f in fields(cls) if f.name not in record]


def _empty(record: dict, names: tuple[str, ...]) -> list[str]:
    return [f"{name} is empty" for name in names if name in record and not record[name]]


def _enum(record: dict, name: str, allowed: tuple[str, ...]) -> list[str]:
    if name in record and record[name] not in allowed:
        return [f"{name} must be one of {', '.join(allowed)}, got {record[name]!r}"]
    return []


def validate_question(record: dict) -> list[str]:
    return [
        *_missing(record, Question),
        *_enum(record, "kind", QUESTION_KINDS),
        *_enum(record, "content_type", CONTENT_TYPES),
        *_empty(record, ("item_id", "lecture_id", "question", "answer")),
    ]


def validate_mistake(record: dict) -> list[str]:
    problems = [
        *_missing(record, Mistake),
        *_enum(record, "style", STYLES),
        *_enum(record, "content_type", CONTENT_TYPES),
        *_enum(record, "error_location", ERROR_LOCATIONS),
        *_empty(record, ("item_id", "lecture_id", "question", "answer_key")),
    ]
    if not _TIMESTAMP.match(str(record.get("timestamp", ""))):
        problems.append(f"timestamp must be HH:MM:SS, got {record.get('timestamp')!r}")
    start, end = record.get("clip_start"), record.get("clip_end")
    if isinstance(start, int | float) and isinstance(end, int | float) and not 0 <= start < end:
        problems.append(
            f"clip bounds must satisfy 0 <= clip_start < clip_end, got {start} and {end}"
        )
    return problems


def to_timestamp(seconds: float) -> str:
    total = int(round(seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def from_timestamp(timestamp: str) -> float:
    hours, minutes, seconds = timestamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def read_jsonl(path: Path | str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: Path | str, records) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for record in records:
            data = asdict(record) if is_dataclass(record) else record
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
