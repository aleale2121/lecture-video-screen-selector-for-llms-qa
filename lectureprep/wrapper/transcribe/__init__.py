import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Segment:
    start: float
    end: float
    text: str


def write_segments(path: Path, segments: list[Segment], source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for segment in segments:
            f.write(json.dumps({**asdict(segment), "source": source}, ensure_ascii=False) + "\n")


def read_segments(path: Path) -> list[Segment]:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return [Segment(r["start"], r["end"], r["text"]) for r in map(json.loads, lines)]


def transcribe(
    video: Path, url: str | None = None, whisper_model: str = "small"
) -> tuple[list[Segment], str]:
    # Creator captions when the video has them (a .vtt beside the file, or fetched for a URL),
    # otherwise Whisper on the audio.
    from lectureprep.wrapper.transcribe import captions

    vtt = next(iter(sorted(video.parent.glob(f"{video.stem}*.vtt"))), None)
    if vtt is None and url:
        from lectureprep.media.download import download_captions

        vtt = download_captions(url, video.parent)
    if vtt is not None:
        segments = captions.load(vtt)
        if segments:
            return segments, "captions"
    from lectureprep.wrapper.transcribe import whisper

    return whisper.transcribe(video, whisper_model), "whisper"
