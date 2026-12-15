import json
from pathlib import Path

from lectureprep import config
from lectureprep.records import PreparedLine, from_timestamp


def _stamp(seconds: float, fmt: str) -> str:
    total_ms = int(round(seconds * 1000))
    h, rest = divmod(total_ms, 3600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    sep = "," if fmt == "srt" else "."
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def cues(
    lines: list[PreparedLine], notes: list[dict], note_sec: float = 6.0
) -> list[tuple[float, float, str]]:
    # One cue per screen with its lines, one per screen description, one per Rule 2 note at
    # the claim's timestamp: what plays over the original video.
    out: list[tuple[float, float, str]] = []
    by_screen: dict[str, list[PreparedLine]] = {}
    for line in lines:
        if line.kind == "screen":
            by_screen.setdefault(line.screen_id, []).append(line)
        elif line.kind == "screen_desc":
            out.append((line.t_start, line.t_end, f"[screen] {line.text}"))
    for screen in by_screen.values():
        out.append(
            (screen[0].t_start, screen[0].t_end, "[shown] " + "\n".join(x.text for x in screen))
        )
    for note in notes:
        if note.get("timestamp") and note.get("note"):
            t = from_timestamp(note["timestamp"])
            out.append((t, t + note_sec, f"[note] {note['note']}"))
    out.sort(key=lambda c: (c[0], c[1]))
    return out


def write(lines: list[PreparedLine], notes: list[dict], path: Path, fmt: str = "vtt") -> Path:
    blocks = []
    for i, (start, end, text) in enumerate(cues(lines, notes), start=1):
        end = max(end, start + 0.5)
        if fmt == "srt":
            blocks.append(f"{i}\n{_stamp(start, fmt)} --> {_stamp(end, fmt)}\n{text}\n")
        else:
            blocks.append(f"{_stamp(start, fmt)} --> {_stamp(end, fmt)}\n{text}\n")
    head = "WEBVTT\n\n" if fmt == "vtt" else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head + "\n".join(blocks))
    return path


def notes_for(lecture_id: str) -> list[dict]:
    path = config.PREPARED / f"{lecture_id}.notes.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
