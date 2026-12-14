import argparse
from pathlib import Path

from lectureprep import config
from lectureprep import lectures as catalogue
from lectureprep.media.download import youtube_id
from lectureprep.models import adapter
from lectureprep.prepare import find_video
from lectureprep.screens import detect, reader
from lectureprep.screens.selector import DETECTOR_PARAMS, Selector


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find and read the screens of a list of lectures with a local reader, so a "
        "later preparation finds every reading in the cache."
    )
    parser.add_argument("lectures", type=Path, help="file of lecture ids, one per line")
    parser.add_argument("--reader", default="glm")
    parser.add_argument("--video-dir", type=Path, help="folder of other copies of the videos")
    args = parser.parse_args()

    model = adapter(args.reader)
    client = model.client()
    selector = Selector()
    total = 0
    for lid in args.lectures.read_text().split():
        lecture = catalogue.load(lid)
        name = f"{youtube_id(lecture.youtube_url)}.mp4"
        other = args.video_dir / name if args.video_dir else None
        sharp = other is not None and other.exists()
        video = other if sharp else find_video(lecture.youtube_url)
        # The same id run_study3.py gives the lecture, so the frames are found again.
        suffix = "-selb" + (f"-{args.video_dir.name}" if sharp else "") + f"-{args.reader}"
        try:
            shots = detect.detect(video, "slides", config.SCREENS / (lid + suffix), DETECTOR_PARAMS)
            kept, _ = selector.filter(shots)
            for shot in kept:
                reader.read(model.complete, client, shot.frame, config.MODEL_IDS[args.reader],
                            as_text=getattr(model, "PLAIN_TEXT", False))  # fmt: skip
        except Exception as error:
            print(f"{lid}: failed, {str(error)[:200]}", flush=True)
            continue
        total += len(kept)
        print(
            f"{lid}{suffix}: {len(shots)} screens found, {len(kept)} read, {total} so far",
            flush=True,
        )


if __name__ == "__main__":
    main()
