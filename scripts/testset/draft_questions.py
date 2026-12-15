import argparse
import random
from collections import Counter
from pathlib import Path

from lectureprep import config
from lectureprep.records import read_jsonl, write_jsonl
from lectureprep.testset import drafting, pools


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a language model whether each clean candidate is worth a question, "
        "and to draft the question and its answer key."
    )
    parser.add_argument("--kind", choices=("shown_only", "speech_check"), default="shown_only")
    parser.add_argument("--limit", type=int, default=5, help="candidates to judge this run")
    parser.add_argument("--types", nargs="*", default=None, help="content types to judge")
    parser.add_argument("--provider", choices=("deepseek", "openai"), default="deepseek")
    parser.add_argument("--model", default=None, help="defaults to the provider's pinned model")
    parser.add_argument("--sample", type=int, default=0, help="judge a random sample of this size")
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--with-images", action="store_true", help="send the slide image too")
    parser.add_argument("--dry-run", action="store_true", help="estimate the cost and stop")
    parser.add_argument(
        "--candidates", type=Path, default=config.CACHE / "shown_only_candidates_clean.jsonl"
    )
    parser.add_argument(
        "--speech", type=Path, default=config.CACHE / "speech_check_candidates.jsonl"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    args.model = args.model or config.MODEL_IDS[args.provider]
    if args.out is None:
        name = "candidate_judgements" if args.kind == "shown_only" else "speech_judgements"
        suffix = "" if args.provider == "openai" else f"_{args.provider}"
        args.out = config.CACHE / f"{name}{suffix}.jsonl"

    if args.kind == "speech_check":
        candidates = pools.speech_check_pool(read_jsonl(args.speech))
    else:
        by_type = pools.shown_only_pools(read_jsonl(args.candidates))
        candidates = [
            c
            for kind, pool in by_type.items()
            if not args.types or kind in args.types
            for c in pool
        ]
    done = (
        {(j["lecture_id"], j["screen_index"]): j for j in read_jsonl(args.out)}
        if args.out.exists()
        else {}
    )
    if args.sample:
        candidates = random.Random(args.seed).sample(candidates, args.sample)
    todo = [c for c in candidates if (c["lecture_id"], c["screen_index"]) not in done]
    # A partial run should spread over lectures and sources, not take the first files.
    random.Random(args.seed).shuffle(todo)
    todo = todo[: args.limit]

    tokens = sum(drafting.estimate_tokens(c, args.with_images, args.kind) for c in todo)
    print(f"{len(candidates)} candidates, {len(done)} judged, {len(todo)} this run")
    usd = drafting.cost(tokens, 60 * len(todo), args.model)
    print(f"about {tokens:,} tokens in, {args.model}: ${usd:.2f}")
    if args.dry_run or not todo:
        return

    if args.provider == "deepseek":
        from lectureprep.models import deepseek

        client = deepseek.client()
    else:
        from openai import OpenAI

        client = OpenAI(api_key=config.api_key("openai"))
    spent = 0.0
    try:
        for i, c in enumerate(todo, start=1):
            image = config.ROOT / c["screen_image"] if args.with_images else None
            if image is not None and not image.exists():
                # The archive lacks a couple of screen images; judge those from the text.
                image = None
            result = drafting.draft(client, c, args.model, image, kind=args.kind)
            spent += result["usd"]
            done[(c["lecture_id"], c["screen_index"])] = {
                "lecture_id": c["lecture_id"],
                "screen_index": c["screen_index"],
                "source": c["source"],
                "content_type_guess": c.get("content_type_guess", "speech"),
                "target_lines": c["target_lines"],
                **result,
            }
            where = f"{c['lecture_id']} #{c['screen_index']}"
            print(f"{i:4d} {where:16s} {result['verdict']:6s} {result['reason'][:80]}")
    finally:
        # A billing or network error must not lose the replies already paid for.
        write_jsonl(args.out, done.values())

    verdicts = Counter(j["verdict"] for j in done.values())
    print(f"\nspent ${spent:.2f} this run; verdicts so far:", dict(verdicts))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
