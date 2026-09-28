import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lectureprep",
        description="Prepare a lecture video once, then answer from what was said and shown.",
    )
    sub = parser.add_subparsers(dest="command")

    prepare = sub.add_parser("prepare", help="build the prepared transcript for a video")
    prepare.add_argument("video", help="path to a video file, or a URL")

    answer = sub.add_parser("answer", help="answer a request from a prepared transcript")
    answer.add_argument("lecture_id")
    answer.add_argument("request", help='a question, or "notes", "summary", "quiz"')

    export = sub.add_parser("export", help="write the prepared transcript as a caption file")
    export.add_argument("lecture_id")
    export.add_argument("--format", choices=["vtt", "srt"], default="vtt")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    print(f"{args.command}: not built yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
