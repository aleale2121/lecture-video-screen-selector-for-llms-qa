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

    def answering(command: argparse.ArgumentParser) -> None:
        command.add_argument("--at", help="the moment a question is about, HH:MM:SS")
        command.add_argument(
            "--provider", choices=PROVIDERS, default="deepseek", help="answering model"
        )
        command.add_argument(
            "--from",
            dest="use",
            choices=("screens", "text"),
            help="answer from the transcript with the selected screens as images, or from the "
            "prepared transcript; default: text if the text step was run, else screens",
        )
        command.add_argument("--no-rule2", action="store_true", help="skip Rule 2 (text only)")
        command.add_argument("--window-min", type=float, help="minutes each side of the moment")
        command.add_argument("--json", action="store_true", help="print the full result as JSON")

    sub = parser.add_subparsers(dest="command")

    prepare = sub.add_parser(
        "prepare",
        help="transcribe a video and select its screens; needs no API key unless --to-text "
        "or --ask is given",
    )
    prepare.add_argument("video", help="path to a video file, or a URL")
    prepare.add_argument("--style", choices=STYLES, default="slides")
    prepare.add_argument("--lecture-id", help="default: the YouTube id or the file name")
    prepare.add_argument(
        "--to-text",
        action="store_true",
        help="optional step: also convert the selected screens to text with --reader and "
        "--vision, giving the prepared transcript",
    )
    prepare.add_argument(
        "--reader",
        choices=(*PROVIDERS, "glm"),
        default="deepseek",
        help="with --to-text, the model that reads each screen; glm is GLM-OCR on this machine",
    )
    prepare.add_argument(
        "--vision",
        choices=PROVIDERS,
        default="deepseek",
        help="with --to-text, the model that describes figures",
    )
    prepare.add_argument("--whisper-model", default="small")
    prepare.add_argument("--force", action="store_true", help="rebuild even if prepared")
    prepare.add_argument(
        "--selector",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="trained screen selector: detector at threshold 5, then new slide, "
        "same slide or no slide per screen",
    )
    prepare.add_argument(
        "--ask", metavar="QUESTION", help="end to end: prepare, then answer this request"
    )
    answering(prepare)

    answer = sub.add_parser("answer", help="answer a request from a prepared transcript")
    answer.add_argument("lecture_id")
    answer.add_argument("request", help='a question, or "notes", "summary", "quiz", "companion"')
    answering(answer)

    export = sub.add_parser("export", help="write the prepared transcript as a caption file")
    export.add_argument("lecture_id")
    export.add_argument("--format", choices=["vtt", "srt"], default="vtt")
    export.add_argument("--out", type=Path, help="default: data/cache/prepared/<id>.<format>")

    return parser


def report(summary: dict) -> None:
    selector = summary.get("selector")
    found = selector["candidates"] if selector else summary["n_screens"]
    print(f"lecture id:  {summary['lecture_id']}")
    print(f"transcript:  {summary['n_speech']} lines ({summary['transcript_source']}), "
          f"{config.TRANSCRIPTS / (summary['lecture_id'] + '.jsonl')}")  # fmt: skip
    frames = config.SCREENS / summary["lecture_id"] / ("selected" if selector else "")
    print(f"screens:     {found} detected, {summary['n_screens']} selected, {frames}")
    if summary.get("text_step", True):
        print(f"text step:   {summary['n_vision_calls']} screens described, "
              f"${summary['usd']:.2f}, {summary['prepared']}")  # fmt: skip
    else:
        print("text step:   not run (add --to-text)")
    print(f"summary:     {config.PREPARED / (summary['lecture_id'] + '.summary.json')}")


def ask(args: argparse.Namespace, lecture_id: str, request: str) -> None:
    from lectureprep.wrapper import answer, prepare

    use = args.use
    if use is None:
        _, summary = prepare.load(lecture_id)
        use = "text" if summary.get("text_step", True) else "screens"
    result = answer.answer(
        lecture_id,
        request,
        args.at,
        args.provider,
        not args.no_rule2,
        args.window_min,
        log=lambda line: print(line, file=sys.stderr),
        use=use,
    )
    if args.json:
        print(json.dumps(result, indent=1, ensure_ascii=False))
    else:
        print(result["answer"])
        print(f"\n(${result['cost']['usd']:.4f}, {result['cost']['seconds']} s"
              f"{', Rule 2 fired' if result['rule2_fired'] else ''})")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return run(args)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        # A missing API key or an unprepared lecture is said in one line, not as a traceback.
        print(error, file=sys.stderr)
        return 2


def run(args: argparse.Namespace) -> int:
    if args.command == "prepare":
        if not args.video.startswith("http") and not Path(args.video).exists():
            print(f"no such video: {args.video}", file=sys.stderr)
            return 2
        from lectureprep.wrapper import prepare

        _, summary = prepare.prepare(
            args.video, args.style, args.lecture_id, args.reader, args.vision,
            args.whisper_model, use_selector=args.selector, to_text=args.to_text,
            force=args.force,
        )  # fmt: skip
        report(summary)
        if args.ask:
            print()
            ask(args, summary["lecture_id"], args.ask)
        return 0
    if args.command == "answer":
        ask(args, args.lecture_id, args.request)
        return 0
    if args.command == "export":
        from lectureprep.wrapper import prepare
        from lectureprep.wrapper.export import captions

        lines, _ = prepare.load(args.lecture_id)
        out = args.out or config.PREPARED / f"{args.lecture_id}.{args.format}"
        captions.write(lines, captions.notes_for(args.lecture_id), out, args.format)
        print(out)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
