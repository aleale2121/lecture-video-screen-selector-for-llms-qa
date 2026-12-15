"""Store every labelled screen as a small grey frame, the form the features are computed from.

Each label names a lecture video and the second at which the detector saw a change. The videos
are downloaded when they are not on disk; the frames are not part of the repository.
"""

import argparse
import collections
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from common import LABELS, SCREENS, read_jsonl
from PIL import Image

from lectureprep import config
from lectureprep.datasets import lectures as catalogue
from lectureprep.media.download import download_video, youtube_id
from lectureprep.wrapper.screens import detect

SIZE = (256, 144)
# A screen is taken two seconds after the change, when it has settled.
SETTLE = 2
LPM_VIDEOS = config.RAW / "youtube" / "lpm_selector"


def is_lpm(lecture: str) -> bool:
    # An LPM video is named "<speaker>_<YouTube id>"; an M3AV lecture by its dataset id.
    return "_" in lecture


def video_of(lecture: str) -> Path:
    if is_lpm(lecture):
        video_id = lecture.split("_", 1)[1]
        return download_video(f"https://www.youtube.com/watch?v={video_id}", LPM_VIDEOS, 480)
    url = catalogue.load(lecture).youtube_url
    folder = catalogue.video_dir(lecture)
    path = folder / f"{youtube_id(url)}.mp4"
    return path if path.exists() else download_video(url, folder)


def cut(video: Path, at: float, folder: str) -> np.ndarray:
    out = Path(folder) / "frame.jpg"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{at:.2f}", "-i", str(video),
         "-frames:v", "1", "-vf", "scale=960:-2", "-q:v", "3", str(out)],
        check=True,
    )  # fmt: skip
    return np.asarray(Image.open(out).convert("L").resize(SIZE, Image.BILINEAR))


def screens(lecture: str, times: list[int]) -> np.ndarray:
    video = video_of(lecture)
    frames = detect.grey_frames(video, size=SIZE)
    if not is_lpm(lecture):
        return np.stack([frames[min(t + SETTLE, len(frames) - 1)] for t in times])
    # The LPM screens were cut one by one, which keeps the video's own proportions.
    with tempfile.TemporaryDirectory() as folder:
        return np.stack([cut(video, min(t + SETTLE, len(frames) - 0.5), folder) for t in times])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lectures", nargs="*", help="default: every labelled video")
    args = parser.parse_args()
    times = collections.defaultdict(dict)
    for row in read_jsonl(LABELS):
        times[row["lecture"]][row["index"]] = row["t"]
    SCREENS.mkdir(parents=True, exist_ok=True)
    for lecture in args.lectures or sorted(times):
        out = SCREENS / f"{lecture}.npz"
        if out.exists():
            continue
        t = [times[lecture][i] for i in range(len(times[lecture]))]
        try:
            settled = screens(lecture, t)
        except Exception as error:  # noqa: BLE001
            # A video removed from YouTube must not end the run.
            print(f"{lecture}: not available ({type(error).__name__})", flush=True)
            continue
        np.savez_compressed(out, t=np.array(t, np.int32), cand=settled)
        print(f"{lecture}: {len(t)} screens", flush=True)


if __name__ == "__main__":
    main()
