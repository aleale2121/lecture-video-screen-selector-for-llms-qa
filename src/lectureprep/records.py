import json
import re
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

SOURCES = ("m3av", "mlp", "youtube")
STYLES = ("slides", "whiteboard", "screen_rec")
CONTENT_TYPES = ("equation", "code", "table", "diagram", "prose")
KINDS = ("shown_only", "speech_check")
GRADE_MODES = ("exact", "normalized", "judge")
CHANGE_TYPES = ("number", "sign", "method_name", "result")
ERROR_LOCATIONS = ("speech", "slide", "transcript")
POPULARITY = ("popular", "obscure")
LINE_KINDS = ("speech", "screen", "screen_desc")
LINE_SOURCES = ("captions", "whisper", "reader", "vision")
RULE1_REASONS = ("missing_from_speech", "figure", "diagram", "handwriting", "low_conf", "none")
VERDICTS = ("lecture", "textbook", "flags", "other")


@dataclass
class TestItem:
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


@dataclass
class Study2Item(TestItem):
    original_claim: str = ""
    changed_claim: str = ""
    change_type: str = ""
    error_location: str = ""
    real_mistake: bool = False
    popularity: str = ""
    altered_asset: str = ""
    errata_source: str = ""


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


@dataclass
class RunResult:
    run_id: str
    study: str
    item_id: str
    model: str
    model_id: str
    condition: str
    prompt_style: str
    altered: bool
    input_mode: str
    n_frames: int
    prompt_hash: str
    answer: str
    correct: bool | None = None
    needs_screen: bool | None = None
    grade_mode: str = ""
    grader_model: str = ""
    verdict: str = ""
    false_flag: bool | None = None
    rule2_fired: bool = False
    rule2_claims: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0
    seconds: float = 0.0
    cache_hit: bool = False
    error: str = ""
    ts: str = ""


_ENUMS = {
    "source": SOURCES,
    "style": STYLES,
    "content_type": CONTENT_TYPES,
    "kind": KINDS,
    "grade_mode": GRADE_MODES,
}
_STUDY2_ENUMS = {"error_location": ERROR_LOCATIONS, "popularity": POPULARITY}
_TIMESTAMP = re.compile(r"^\d{2}:\d{2}:\d{2}$")


def validate(record: dict, study: str = "study1") -> list[str]:
    cls = Study2Item if study == "study2" else TestItem
    problems = [f"missing {f.name}" for f in fields(cls) if f.name not in record]
    enums = {**_ENUMS, **_STUDY2_ENUMS} if study == "study2" else _ENUMS
    for name, allowed in enums.items():
        if name in record and record[name] not in allowed:
            problems.append(f"{name} must be one of {', '.join(allowed)}, got {record[name]!r}")
    if (
        study == "study2"
        and "change_type" in record
        and not record.get("real_mistake")
        and record["change_type"] not in CHANGE_TYPES
    ):
        problems.append(f"change_type must be one of {', '.join(CHANGE_TYPES)} unless real_mistake")
    if not _TIMESTAMP.match(str(record.get("timestamp", ""))):
        problems.append(f"timestamp must be HH:MM:SS, got {record.get('timestamp')!r}")
    start, end = record.get("clip_start"), record.get("clip_end")
    if isinstance(start, int | float) and isinstance(end, int | float) and not 0 <= start < end:
        problems.append(
            f"clip bounds must satisfy 0 <= clip_start < clip_end, got {start} and {end}"
        )
    for name in ("slide_text", "shown_only"):
        value = record.get(name)
        if value is not None and not (
            isinstance(value, list) and all(isinstance(x, str) for x in value)
        ):
            problems.append(f"{name} must be a list of strings")
    for name in ("verified", "real_mistake"):
        if name in record and not isinstance(record[name], bool):
            problems.append(f"{name} must be true or false")
    for name in ("item_id", "lecture_id", "question", "answer_key"):
        if name in record and not record[name]:
            problems.append(f"{name} is empty")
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
