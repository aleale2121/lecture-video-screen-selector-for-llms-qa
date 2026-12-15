import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lectureprep import config

SIZE = (64, 36)


@dataclass
class Shot:
    index: int
    start: float
    end: float
    frame: Path
    build: bool = False  # found by the build rule, not by a jump in the whole picture


def grey_frames(video: Path, fps: float = 1.0, size: tuple[int, int] = SIZE) -> np.ndarray:
    # One tiny grey frame per second straight from ffmpeg: an hour is 3,600 x 64 x 36 bytes.
    width, height = size
    command = [
        "ffmpeg", "-loglevel", "error", "-i", str(video),
        "-vf", f"fps={fps},scale={width}:{height}", "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ]  # fmt: skip
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    n = len(raw) // (width * height)
    return np.frombuffer(raw[: n * width * height], dtype=np.uint8).reshape(n, height, width)


def differences(frames: np.ndarray) -> np.ndarray:
    # Mean absolute difference between each frame and the one before, on the 0-255 scale.
    if len(frames) < 2:
        return np.zeros(0)
    return np.abs(frames[1:].astype(np.int16) - frames[:-1].astype(np.int16)).mean(axis=(1, 2))


def ink(frames: np.ndarray) -> np.ndarray:
    # The share of pixels far from the board's own brightness: writing on a white or a black
    # board, whichever the board is.
    if len(frames) == 0:
        return np.zeros(0)
    board = np.median(frames, axis=(1, 2), keepdims=True)
    return (np.abs(frames.astype(np.int16) - board) > 40).mean(axis=(1, 2))


def _spike_level(diffs: np.ndarray, threshold: float, ratio: float) -> float:
    # A camera view of the speaker moves a little all the time; a spike is well above that.
    usual = float(np.median(diffs)) if len(diffs) else 0.0
    return max(threshold, ratio * usual)


def slide_changes(diffs: np.ndarray, threshold: float, ratio: float = 3.0) -> list[int]:
    # A new screen starts on the first frame after a spike settles; a transition animation
    # spans several spiking frames and counts once.
    level = _spike_level(diffs, threshold, ratio)
    starts, spiking = [0], False
    for i, d in enumerate(diffs):
        if d > level:
            spiking = True
        elif spiking:
            starts.append(i)
            spiking = False
    return starts


def build_changes(
    frames: np.ndarray, starts: list[int], share: float, gap: int, level: int = 25, still: int = 10
) -> list[int]:
    # A line added to a slide that is already showing moves the mean far too little to spike.
    # Within each screen, count the pixels that differ from the screen as it was captured and
    # have held still for two seconds, so a speaker's camera window, which never holds still,
    # is left out; when their share passes `share`, the screen is looked at again.
    f = frames.astype(np.int16)
    found = []
    bounds = sorted(starts) + [len(f)]
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        last = min(a + 1, b - 1)
        ref = f[last]
        for i in range(last + 2, b):
            if i - last < gap:
                continue
            held = (np.abs(f[i] - f[i - 1]) <= still) & (np.abs(f[i] - f[i - 2]) <= still)
            if ((np.abs(f[i] - ref) > level) & held).mean() > share:
                found.append(i)
                ref, last = f[i], i
    return found


def whiteboard_changes(inks: np.ndarray, drop: float) -> list[int]:
    # The board is erased when the ink share falls sharply; the screen worth reading is the
    # last full board, so a screen ends at the frame before the drop and the next begins there.
    starts = [0]
    for i in range(1, len(inks)):
        if inks[i - 1] - inks[i] > drop:
            starts.append(i)
    return starts


def screen_rec_changes(diffs: np.ndarray, threshold: float, still_sec: int) -> list[int]:
    # Editing is a run of changes; the screen to read is the one that holds still afterwards.
    starts, changing, still = [0], False, 0
    for i, d in enumerate(diffs):
        if d > threshold:
            changing, still = True, 0
        elif changing:
            still += 1
            if still >= still_sec:
                starts.append(i - still + 1)
                changing, still = False, 0
    return starts


def changes(frames: np.ndarray, style: str, params: dict | None = None) -> list[int]:
    p = {**config.WRAPPER, **(params or {})}
    diffs = differences(frames)
    if style == "whiteboard":
        starts = whiteboard_changes(ink(frames), p["whiteboard_drop"])
    elif style == "screen_rec":
        starts = screen_rec_changes(diffs, p["slide_threshold"], int(p["still_sec"]))
    else:
        starts = slide_changes(diffs, p["slide_threshold"], p["spike_ratio"])
        if p["build_share"]:
            starts = starts + build_changes(frames, starts, p["build_share"], p["build_gap_sec"])
    return _drop_short(sorted(set(starts)), len(frames), p["min_screen_sec"] * p["fps"])


def _drop_short(starts: list[int], n: int, min_frames: float) -> list[int]:
    kept: list[int] = []
    for s in starts:
        if s >= n:
            continue
        if kept and s - kept[-1] < min_frames:
            kept[-1] = s if kept[-1] == 0 and s < min_frames else kept[-1]
            continue
        kept.append(s)
    return kept or [0]


def save_frame(video: Path, at: float, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{at:.3f}", "-i", str(video),
        "-frames:v", "1", "-q:v", "2", str(out),
    ]  # fmt: skip
    subprocess.run(command, check=True)
    return out


def detect(video: Path, style: str, out_dir: Path, params: dict | None = None) -> list[Shot]:
    p = {**config.WRAPPER, **(params or {})}
    frames = grey_frames(video, p["fps"])
    starts = changes(frames, style, p)
    jumps = set(changes(frames, style, {**p, "build_share": 0.0})) if p["build_share"] else None
    total = len(frames) / p["fps"]
    shots = []
    for i, s in enumerate(starts):
        start = s / p["fps"]
        end = starts[i + 1] / p["fps"] if i + 1 < len(starts) else total
        # Slides and recordings are read once settled, a board just before it is erased.
        at = max(start, end - 1.0) if style == "whiteboard" else min(start + 1.0, end - 0.1)
        # The frame count rounds the length up, so the last second may hold no picture.
        at = max(0.0, min(at, total - 1.0))
        frame = out_dir / f"{i:03d}.jpg"
        if not frame.exists():
            save_frame(video, at, frame)
        shots.append(Shot(i, start, end, frame, jumps is not None and s not in jumps))
    return shots
