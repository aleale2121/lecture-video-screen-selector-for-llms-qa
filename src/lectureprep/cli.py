import argparse
import json
import sys
from pathlib import Path

from lectureprep import config
from lectureprep.records import STYLES

PROVIDERS = ("deepseek", "openai", "anthropic", "google")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lectureprep",
        description="Prepare a lecture video once, then answer from what was said and shown.",
    )
    sub = parser.add_subparsers(dest="command")

    prepare = sub.add_parser("prepare", help="build the prepared transcript for a video")
    prepare.add_argument("video", help="path to a video file, or a URL")
    prepare.add_argument("--style", choices=STYLES, default="slides")
    prepare.add_argument("--lecture-id", help="default: the YouTube id or the file name")
    prepare.add_argument(
        "--reader",
        choices=(*PROVIDERS, "glm"),
        default="deepseek",
        help="document reader; glm is GLM-OCR run on this machine",
    )
    prepare.add_argument("--vision", choices=PROVIDERS, default="deepseek", help="image model")
    prepare.add_argument("--whisper-model", default="small")
    prepare.add_argument("--force", action="store_true", help="rebuild even if prepared")
    prepare.add_argument(
        "--selector",
        action="store_true",
        help="trained screen selector: detector at threshold 5, then new slide, "
        "same slide or no slide per screen",
    )

    prepare.add_argument(
        "--quarters",
        action="store_true",
        help="the reader also gets the four quarters of each screen, enlarged",
    )

    answer = sub.add_parser("answer", help="answer a request from a prepared transcript")
    answer.add_argument("lecture_id")
    answer.add_argument("request", help='a question, or "notes", "summary", "quiz", "companion"')
    answer.add_argument("--at", help="the moment a question is about, HH:MM:SS")
    answer.add_argument("--provider", choices=PROVIDERS, default="deepseek", help="answering model")
    answer.add_argument("--no-rule2", action="store_true", help="skip Rule 2 (the ablation)")
    answer.add_argument("--window-min", type=float, help="minutes each side of the moment")
    answer.add_argument("--json", action="store_true", help="print the full result as JSON")

    export = sub.add_parser("export", help="write the prepared transcript as a caption file")
    export.add_argument("lecture_id")
    export.add_argument("--format", choices=["vtt", "srt"], default="vtt")
    export.add_argument("--out", type=Path, help="default: data/cache/prepared/<id>.<format>")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "prepare":
        if not args.video.startswith("http") and not Path(args.video).exists():
            print(f"no such video: {args.video}", file=sys.stderr)
            return 2
        from lectureprep import prepare

        _, summary = prepare.prepare(
            args.video, args.style, args.lecture_id, args.reader, args.vision,
            args.whisper_model, use_selector=args.selector, quarters=args.quarters,
            force=args.force,
        )  # fmt: skip
        print(json.dumps(summary, indent=1))
        return 0
    if args.command == "answer":
        from lectureprep import answer

        result = answer.answer(
            args.lecture_id,
            args.request,
            args.at,
            args.provider,
            not args.no_rule2,
            args.window_min,
            log=lambda line: print(line, file=sys.stderr),
        )
        if args.json:
            print(json.dumps(result, indent=1, ensure_ascii=False))
        else:
            print(result["answer"])
            print(f"\n(${result['cost']['usd']:.4f}, {result['cost']['seconds']} s"
                  f"{', Rule 2 fired' if result['rule2_fired'] else ''})")  # fmt: skip
        return 0
    if args.command == "export":
        from lectureprep import prepare
        from lectureprep.export import captions

        lines, _ = prepare.load(args.lecture_id)
        out = args.out or config.PREPARED / f"{args.lecture_id}.{args.format}"
        captions.write(lines, captions.notes_for(args.lecture_id), out, args.format)
        print(out)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
