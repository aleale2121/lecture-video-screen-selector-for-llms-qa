import re
from pathlib import Path

from lectureprep.wrapper.transcribe import Segment

_TIME = re.compile(r"(?:(\d+):)?(\d\d):(\d\d)[.,](\d{3})")
_TAG = re.compile(r"<[^>]+>")


def _seconds(match: re.Match) -> float:
    hours, minutes, seconds, millis = match.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000


def parse_vtt(text: str) -> list[Segment]:
    cues = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        timing = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing is None:
            continue
        times = list(_TIME.finditer(lines[timing]))
        if len(times) < 2:
            continue
        body = " ".join(_TAG.sub("", line).strip() for line in lines[timing + 1 :])
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            cues.append(Segment(_seconds(times[0]), _seconds(times[1]), body))
    return merge_rolling(cues)


def merge_rolling(cues: list[Segment]) -> list[Segment]:
    # YouTube captions repeat the previous line and roll two lines forward one at a time.
    merged: list[Segment] = []
    for cue in cues:
        words = cue.text.split()
        if merged:
            previous = merged[-1].text.split()
            longest = min(len(previous), len(words))
            overlap = next((k for k in range(longest, 0, -1) if previous[-k:] == words[:k]), 0)
            words = words[overlap:]
            if not words:
                merged[-1].end = max(merged[-1].end, cue.end)
                continue
        merged.append(Segment(cue.start, cue.end, " ".join(words)))
    return merged


def load(path: Path) -> list[Segment]:
    return parse_vtt(Path(path).read_text())
