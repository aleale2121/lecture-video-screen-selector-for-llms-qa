"""Paths and helpers shared by the selector scripts.

Tracked inputs are under data/selector: one label per detected screen, the lecture split and
the pairs built from them. The screens themselves (grey 256 x 144 frames, one .npz per video
with the array `cand`) and their features come from the videos and stay under data/cache.
"""

import json

import numpy as np

from lectureprep import config

DATA = config.DATA / "selector"
LABELS = DATA / "screen_labels.jsonl"
PAIRS = DATA / "pairs.jsonl"
SPLIT = DATA / "split.json"
SCREENS = config.CACHE / "selector" / "screens"
FEATURES = config.CACHE / "selector" / "features.npz"
NEW, SAME, NONE = 0, 1, 2
NAMES = ("new slide", "same slide", "no slide")


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def frames_of(lecture: str) -> np.ndarray:
    return np.load(SCREENS / f"{lecture}.npz")["cand"]


def identity(row: dict):
    """The dataset slide a screen shows, "x" for a slide the dataset does not list, None for
    a screen with no slide."""
    if row["label"] == "drop":
        return None
    if row["label"] == "same":
        return row["interval"]
    if row.get("why") == "opening_card" or row.get("kind") == "other_slide":
        return "x"
    return row["slide"]


def score(y: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    pred = probs.argmax(1)
    f1 = []
    for c in range(3):
        hit = ((pred == c) & (y == c)).sum()
        f1.append(2 * hit / max(1, (pred == c).sum() + (y == c).sum()))
    return float((pred == y).mean()), float(np.mean(f1))
