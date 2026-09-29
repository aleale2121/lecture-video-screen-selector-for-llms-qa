import argparse
import sys
from pathlib import Path

from yt_dlp.utils import DownloadError

from lectureprep import config
from lectureprep.media import download
from lectureprep.transcribe import captions, write_segments


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch a lecture's video and transcript: creator captions, else Whisper."
    )
    parser.add_argument("urls", nargs="+")
    parser.add_argument("--videos", type=Path, default=config.RAW / "youtube" / "study2")
    parser.add_argument("--transcripts", type=Path, default=config.CACHE / "transcripts")
    parser.add_argument("--max-height", type=int, default=720)
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument(
        "--no-whisper", action="store_true", help="stop at captions and say which need Whisper"
    )
    args = parser.parse_args()

    failed = 0
    for url in args.urls:
        video_id = download.youtube_id(url)
        try:
            video = download.download_video(url, args.videos, args.max_height)
            vtt = download.download_captions(url, args.videos)
        except DownloadError as error:
            failed += 1
            print(f"failed  {video_id}  {str(error).splitlines()[-1][:100]}")
            continue
        if vtt:
            segments, source = captions.load(vtt), "captions"
        elif args.no_whisper:
            print(f"needs whisper  {video_id}  {video.name}")
            continue
        else:
            from lectureprep.transcribe import whisper

            segments, source = whisper.transcribe(video, args.whisper_model), "whisper"
        out = args.transcripts / f"{video_id}.jsonl"
        write_segments(out, segments, source)
        print(f"ok      {video_id}  {source}, {len(segments)} segments -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
