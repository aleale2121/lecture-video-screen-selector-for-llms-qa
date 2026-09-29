import re
from pathlib import Path

import yt_dlp

_ID = re.compile(r"(?:v=|youtu\.be/|/shorts/|/live/)([A-Za-z0-9_-]{11})")


def youtube_id(url: str) -> str:
    match = _ID.search(url)
    if not match:
        raise ValueError(f"no YouTube id in {url}")
    return match.group(1)


def _options(out_dir: Path, **extra) -> dict:
    return {
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        **extra,
    }


def download_video(url: str, out_dir: Path, max_height: int = 720) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{youtube_id(url)}.mp4"
    if target.exists():
        return target
    options = _options(
        out_dir,
        format=f"bv*[height<={max_height}]+ba/b[height<={max_height}]",
        merge_output_format="mp4",
    )
    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([url])
    return target


def download_captions(url: str, out_dir: Path, lang: str = "en") -> Path | None:
    # Creator captions only. Auto-generated ones are what Whisper replaces (Proposal, Data).
    out_dir.mkdir(parents=True, exist_ok=True)
    video_id = youtube_id(url)
    existing = sorted(out_dir.glob(f"{video_id}.{lang}*.vtt"))
    if existing:
        return existing[0]
    options = _options(
        out_dir,
        skip_download=True,
        writesubtitles=True,
        writeautomaticsub=False,
        subtitleslangs=[f"{lang}.*"],
        subtitlesformat="vtt",
    )
    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([url])
    found = sorted(out_dir.glob(f"{video_id}.{lang}*.vtt"))
    return found[0] if found else None
