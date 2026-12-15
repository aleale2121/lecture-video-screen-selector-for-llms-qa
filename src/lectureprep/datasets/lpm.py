"""The machine-learning course of the LPM dataset, loaded in the same shape as an M3AV lecture."""

import csv
import json
from pathlib import Path

from lectureprep import config
from lectureprep.datasets.m3av import Lecture, Screen, SpeechSegment
from lectureprep.harness import cache

ROOT = config.RAW / "mlp" / "extracted" / "data_oct"
SERIES = ROOT / "ml-1" / "MultimodalMachineLearning"
FRAMES = config.CACHE / "frames" / "mlp"
VIDEOS = config.RAW / "youtube" / "mlp"
# The lecture ids keep the prefix they were first given, "MLP-".
SOURCE = "MLP"
NAME = "CMU multimodal machine learning course"

READ = """\
Transcribe every piece of text on this lecture slide, one line per visual line, in reading \
order. Write any formula in LaTeX between $ signs, exactly as shown. Keep labels of a figure or \
table as separate lines. Reply with JSON only: {"lines": ["...", "..."]}"""


def is_lpm(lecture_id: str) -> bool:
    return lecture_id.startswith("MLP-")


def lecture_ids() -> list[str]:
    if not SERIES.exists():
        return []
    return [f"MLP-ml1-{f.name}" for f in sorted(SERIES.iterdir()) if f.is_dir()]


def folder(lecture_id: str) -> Path:
    return SERIES / lecture_id.rsplit("-", 1)[1]


def lecture_video(folder: Path) -> tuple[str, str]:
    name = next(f.name for f in folder.iterdir() if f.name.endswith("_transcripts.csv"))
    video_id = name[: -len("_transcripts.csv")]
    for row in csv.DictReader(open(ROOT / "raw_video_links.csv")):
        if row["video_id"].replace(".mp4", "") == video_id:
            return video_id, row["youtube_url"]
    raise KeyError(video_id)


def words(folder: Path, video_id: str) -> list[tuple[float, float, str]]:
    rows = csv.DictReader(open(folder / f"{video_id}_transcripts.csv"))
    return [(float(r["Start"]), float(r["End"]), r["Word"]) for r in rows]


def segments(words: list[tuple[float, float, str]], gap: float = 1.0, size: int = 25) -> list:
    # The ASR gives single words, so they are grouped at pauses into lines of a transcript.
    out, run = [], []
    for s, e, w in words:
        if run and (s - run[-1][1] > gap or len(run) >= size):
            out.append(run)
            run = []
        run.append((s, e, w))
    if run:
        out.append(run)
    return [
        SpeechSegment(
            r[0][0], r[-1][1], " ".join(w for _, _, w in r), " ".join(w for _, _, w in r), []
        )
        for r in out
    ]


def frame(lecture_id: str, index: int) -> Path:
    found = sorted((FRAMES / lecture_id / f"{index:03d}").glob("frame_*.jpg"))
    return found[0] if found else FRAMES / lecture_id / f"{index:03d}" / "frame_000.jpg"


def lines_of(image: Path) -> list[str]:
    # The slide text is DeepSeek's reading, taken from the response cache; no new call is made.
    if not image.exists():
        return []
    path = cache.RESPONSES / f"{cache.key(config.MODEL_IDS['deepseek'], READ, [image])}.json"
    if not path.exists():
        return []
    try:
        data = json.loads(json.loads(path.read_text())["answer"])
    except (json.JSONDecodeError, KeyError):
        return []
    return [str(line).strip() for line in data.get("lines", []) if str(line).strip()]


def load(lecture_id: str) -> Lecture:
    where = folder(lecture_id)
    video_id, url = lecture_video(where)
    spoken = words(where, video_id)
    speech = segments(spoken)
    starts = [float(x) for x in (where / "segments.txt").read_text().split()]
    total = max(speech[-1].end if speech else 0.0, starts[-1] + 1.0)
    screens = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else total
        image = frame(lecture_id, i)
        said = " ".join(w for s, e, w in spoken if e >= start and s <= end)
        screens.append(Screen(image, start, end, "\n".join(lines_of(image)), said, "deepseek"))
    return Lecture(lecture_id, SOURCE, url, speech, screens)
