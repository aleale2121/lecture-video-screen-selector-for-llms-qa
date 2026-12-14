"""Turn the screen labels into training pairs: a held screen, the next screen, and whether
the next one is a new slide, the same slide or no slide."""

import collections
import json
import random

import numpy as np
from common import LABELS, NAMES, NEW, NONE, PAIRS, SAME, SPLIT, frames_of, identity, read_jsonl

# Two screens whose slide is not known by number are called different only when they also
# look different; alike-looking ones may be one slide and are left out.
ALIKE = 0.9


def small(frame: np.ndarray) -> np.ndarray:
    v = frame.astype(np.float32).reshape(36, 4, 64, 4).mean((1, 3))
    v = v - v.mean()
    return (v / (np.linalg.norm(v) + 1e-6)).ravel()


def answer(a: dict, b: dict, alike: float):
    ia, ib = identity(a), identity(b)
    if ib is None:
        return NONE
    if ia != "x" and ib != "x":
        return SAME if ia == ib else NEW
    # An unlisted slide was judged not to be the slide the dataset lists for its own moment.
    if ib == "x" and ia == b["interval"]:
        return NEW
    if ia == "x" and ib == a["interval"]:
        return NEW
    return None if alike >= ALIKE else NEW


def main():
    by_lecture = collections.defaultdict(list)
    for row in read_jsonl(LABELS):
        by_lecture[row["lecture"]].append(row)
    split = json.load(open(SPLIT))
    random.seed(split["seed"])
    val = set(random.sample(split["train"], 40))
    part = {x: "test" for x in split["test"]}
    part.update({x: "val" if x in val else "train" for x in split["train"]})
    # LPM videos get their own split, so the M3AV test lectures stay what they were.
    for lecture in sorted(set(by_lecture) - set(part)):
        part[lecture] = random.choices(["train", "val", "test_lpm"], [0.8, 0.1, 0.1])[0]
    pairs, skipped = [], 0
    for lecture, screens in sorted(by_lecture.items()):
        screens.sort(key=lambda r: r["index"])
        frames = frames_of(lecture)
        held = None
        for b in screens:
            if b["label"] == "out":
                continue
            if held is not None:
                alike = float(small(frames[held["index"]]) @ small(frames[b["index"]]))
                y = answer(held, b, alike)
                if y is None:
                    skipped += 1
                else:
                    pairs.append(
                        {"lecture": lecture, "a": held["index"], "b": b["index"], "y": y,
                         "part": part[lecture]}
                    )  # fmt: skip
            # The newest screen of a slide replaces the one held, as the selector will do.
            if b["label"] != "drop":
                held = b
        # A selector that wrongly held a person shot must recover at the next slide, so
        # training also shows it some pairs whose held screen is a person.
        if part[lecture] == "train":
            usable = [r for r in screens if r["label"] != "out"]
            for d, b in zip(usable, usable[1:], strict=False):
                if d["label"] == "drop" and random.random() < 0.3:
                    y = NONE if b["label"] == "drop" else NEW
                    pairs.append(
                        {"lecture": lecture, "a": d["index"], "b": b["index"], "y": y,
                         "part": "train", "extra": True}
                    )  # fmt: skip
    PAIRS.write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    print(f"{len(pairs)} pairs, {skipped} left out as doubtful")
    for name in ("train", "val", "test", "test_lpm"):
        count = collections.Counter(NAMES[p["y"]] for p in pairs if p["part"] == name)
        videos = len({p["lecture"] for p in pairs if p["part"] == name})
        print(f"  {name:8s} {videos:3d} videos {sum(count.values()):6d} pairs  {dict(count)}")


if __name__ == "__main__":
    main()
