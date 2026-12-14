import subprocess
from pathlib import Path


def duration(video: Path) -> float:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(probe.stdout.strip())


def cut_clip(
    video: Path, start: float, end: float, out: Path, mute: bool = False, height: int | None = None
) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    # -t rather than -to: with -ss before -i, some ffmpeg versions count -to from the seek point.
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{end - start:.3f}",
    ]
    command += ["-i", str(video)]
    command += ["-an"] if mute else ["-c:a", "aac"]
    if height:
        command += ["-vf", f"scale=-2:{height}"]
    command += ["-c:v", "libx264", "-preset", "veryfast", "-movflags", "+faststart", str(out)]
    subprocess.run(command, check=True)
    return out


def sample_frames(video: Path, start: float, end: float, every: float, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{end - start:.3f}",
    ]
    command += [
        "-i",
        str(video),
        "-vf",
        f"fps=1/{every}",
        "-q:v",
        "2",
        str(out_dir / "frame_%03d.jpg"),
    ]
    subprocess.run(command, check=True)
    return sorted(out_dir.glob("frame_*.jpg"))
