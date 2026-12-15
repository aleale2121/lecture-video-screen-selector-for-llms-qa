import argparse
from concurrent.futures import ThreadPoolExecutor

from lectureprep.harness import study2
from lectureprep.media import clip


def fetch(item: dict) -> str:
    moment = study2.seconds(item["timestamp"])
    try:
        video = study2.fetch_clip(item["video_ref"], moment)
        if not study2.frame_paths(item):
            offset = moment - item["clip_start"]
            study2.frames(video, offset, clip.duration(video), study2.FRAMES / item["item_id"])
    except Exception as error:  # noqa: BLE001
        return f"{item['item_id']}: not available ({type(error).__name__})"
    return f"{item['item_id']}: {video.name}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the one-minute clip of every Study 2 item and cut its four frames."
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        for line in pool.map(fetch, study2.load()):
            print(line, flush=True)


if __name__ == "__main__":
    main()
