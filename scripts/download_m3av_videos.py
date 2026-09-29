import argparse
import sys
from pathlib import Path

from yt_dlp.utils import DownloadError

from lectureprep import config, m3av
from lectureprep.media import clip, download
from lectureprep.records import read_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch the YouTube videos of chosen M3AV lectures. Skips ones on disk."
    )
    parser.add_argument("lecture_ids", nargs="*", help="e.g. MLS-03E08")
    parser.add_argument(
        "--from-jsonl", type=Path, help="take lecture_id from every record in this file"
    )
    parser.add_argument("--out", type=Path, default=config.RAW / "youtube" / "m3av")
    parser.add_argument("--max-height", type=int, default=720)
    args = parser.parse_args()

    ids = list(args.lecture_ids)
    if args.from_jsonl:
        ids += [record["lecture_id"] for record in read_jsonl(args.from_jsonl)]
    ids = sorted(set(ids))
    if not ids:
        parser.error("give lecture ids, or --from-jsonl")

    gone = []
    for lecture_id in ids:
        lecture = m3av.load(lecture_id)
        try:
            path = download.download_video(lecture.youtube_url, args.out, args.max_height)
        except DownloadError as error:
            gone.append(lecture_id)
            print(f"gone  {lecture_id}  {lecture.youtube_url}  {str(error).splitlines()[-1][:80]}")
            continue
        video_minutes = clip.duration(path) / 60
        speech_minutes = lecture.duration / 60
        note = (
            ""
            if abs(video_minutes - speech_minutes) < 1
            else "  length differs from the annotations"
        )
        print(
            f"ok    {lecture_id}  {path.name}  video {video_minutes:.1f} min, "
            f"speech ends {speech_minutes:.1f} min{note}"
        )
    print(f"\n{len(ids) - len(gone)} of {len(ids)} on disk; gone: {', '.join(gone) or 'none'}")
    return 1 if gone else 0


if __name__ == "__main__":
    sys.exit(main())
