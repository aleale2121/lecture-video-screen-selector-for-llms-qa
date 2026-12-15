"""Apply the trained head in sequence to the screens of the held-out M3AV lectures, as the
wrapper does, and count the screens selected and the dataset slides still among them."""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
from common import FEATURES, LABELS, NEW, SAME, SPLIT, identity, read_jsonl

from lectureprep import config
from lectureprep.wrapper.screens.selector import make_head, pair_input


def decider(weights: Path):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    z = np.load(FEATURES)
    row = {
        (str(lec), int(i)): k
        for k, (lec, i) in enumerate(zip(z["lecture"], z["index"], strict=True))
    }
    feats = (torch.from_numpy(z["feats"].astype(np.float32)) - ck["mean"]) / ck["std"]
    head = make_head(feats.shape[1] * 4, ck["hidden"]).eval()
    head.load_state_dict(ck["state"])

    def decide(lecture: str, held: int, new: int) -> int:
        a, b = feats[[row[(lecture, held)]]], feats[[row[(lecture, new)]]]
        with torch.no_grad():
            return int(head(pair_input(a, b)).argmax(1))

    return decide


def replay(decide, rows: dict[str, list[dict]], lectures: list[str]) -> collections.Counter:
    total = collections.Counter()
    for lecture in lectures:
        screens = sorted(
            (r for r in rows[lecture] if r["label"] != "out"), key=lambda r: r["index"]
        )
        held = [screens[0]]
        for r in screens[1:]:
            y = decide(lecture, held[-1]["index"], r["index"])
            if y == NEW:
                held.append(r)
            elif y == SAME:
                held[-1] = r
        shown = [identity(r) for r in held]
        slides = {identity(r) for r in screens} - {None, "x"}
        listed = [i for i in shown if i not in (None, "x")]
        total["screens"] += len(screens)
        total["selected"] += len(held)
        total["slides"] += len(slides)
        total["slides selected"] += len(slides & set(shown))
        total["selected, no slide"] += sum(i is None for i in shown)
        total["selected, slide repeated"] += len(listed) - len(set(listed))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=config.SELECTOR_WEIGHTS)
    args = parser.parse_args()
    rows = collections.defaultdict(list)
    for r in read_jsonl(LABELS):
        rows[r["lecture"]].append(r)
    c = replay(decider(args.weights), rows, json.load(open(SPLIT))["test"])
    print(
        f"selected {c['selected']} of {c['screens']} screens; "
        f"{c['slides selected']} of {c['slides']} slides among them "
        f"({c['slides selected'] / c['slides']:.1%}); "
        f"{c['selected, no slide']} selected screens show no slide, "
        f"{c['selected, slide repeated']} repeat a slide"
    )


if __name__ == "__main__":
    main()
