"""The trained screen selector: new slide, same slide or no slide for each detected screen."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from lectureprep import config
from lectureprep.wrapper.screens.detect import Shot

# With the selector behind it the detector fires at a lower threshold, since the selector
# discards the extra screens, and it also reports a screen when lines are added to a slide.
DETECTOR_PARAMS = {"slide_threshold": 5.0, "build_share": 0.01, "build_gap_sec": 5}
# A build screen that lost at most this share of the held view's edges only added to it.
ADDED_ONLY = 0.05
REPLACED_POINTS, REPLACED_SHARE = 150, 0.4
SIZE = (256, 144)
ANSWERS = ("new", "same", "none")
NEW, SAME, NONE = ANSWERS


def _load_frame(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L").resize(SIZE, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def _edges(view: np.ndarray, level: float = 30.0) -> np.ndarray:
    v = view * 255.0
    gx, gy = np.zeros_like(v), np.zeros_like(v)
    gx[:, 1:-1] = v[:, 2:] - v[:, :-2]
    gy[1:-1, :] = v[2:, :] - v[:-2, :]
    return (np.abs(gx) + np.abs(gy)) > level


def _near(edges: np.ndarray, reach: int) -> np.ndarray:
    padded = np.pad(edges, reach)
    h, w = edges.shape
    near = np.zeros_like(edges)
    for dy in range(2 * reach + 1):
        for dx in range(2 * reach + 1):
            near |= padded[dy : dy + h, dx : dx + w]
    return near


def changed(before: np.ndarray, after: np.ndarray, reach: int = 2) -> tuple[int, int, int]:
    # Edge points of the earlier view with no edge near them in the later view, the same the
    # other way round, and the earlier view's edge points.
    was, now = _edges(before), _edges(after)
    gone = int((was & ~_near(now, reach)).sum())
    added = int((now & ~_near(was, reach)).sum())
    return gone, added, int(was.sum())


def removed(before: np.ndarray, after: np.ndarray, reach: int = 2) -> float:
    # Share of the earlier view's edges that are gone: about zero when lines were only added
    # to a slide, high when its content was replaced.
    gone, _, n = changed(before, after, reach)
    return gone / n if n else 0.0


def added_only(before: np.ndarray, after: np.ndarray) -> bool:
    gone, added, n = changed(before, after)
    if not n:
        return True
    # A slide replaced by another on the same design loses few of its edges, since the new
    # text sits where the old did; what gives it away is many points gone and about as many
    # gone as added, and such a pair is left to the trained model.
    replaced = gone >= REPLACED_POINTS and gone >= REPLACED_SHARE * (gone + added)
    return gone / n <= ADDED_ONLY and not replaced


def walk(shots: list[Shot], decide) -> tuple[list[Shot], list[dict]]:
    # Each shot is compared with the one held last. The first is always held so the record
    # never starts empty; the training pairs include a person as the held screen for this.
    if not shots:
        return [], []
    kept, held = [shots[0]], 0
    decisions = [{"shot": shots[0].index, "answer": NEW}]
    for i in range(1, len(shots)):
        answer, probs = decide(held, i)
        decisions.append({"shot": shots[i].index, "answer": answer, "probs": probs})
        if answer == NEW:
            kept.append(shots[i])
            held = i
        elif answer == SAME:
            # A later view of the held slide is the fuller one: it takes the slide's place
            # and keeps the time the slide first appeared.
            kept[-1] = replace(shots[i], start=kept[-1].start)
            held = i
    return kept, decisions


def load_backbone(dev: str):
    from torchvision.models import ViT_B_16_Weights, vit_b_16

    return vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).to(dev).eval()


def backbone_features(backbone, frames: np.ndarray, dev: str):
    # Grey frames in [0, 1], stretched to 224 x 224 for the frozen ViT-B/16. A screen's
    # feature vector is the summary token and the mean patch token side by side.
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(frames), 64):
            x = torch.from_numpy(frames[s : s + 64]).to(dev).float().unsqueeze(1)
            x = torch.nn.functional.interpolate(
                x, size=(224, 224), mode="bilinear", align_corners=False
            )
            x = (x.expand(-1, 3, -1, -1) - mean) / std
            tokens = backbone._process_input(x)
            first = backbone.class_token.expand(len(x), -1, -1)
            tokens = backbone.encoder(torch.cat([first, tokens], 1))
            out.append(torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], 1))
    return torch.cat(out)


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def make_head(width: int, hidden: tuple[int, ...]):
    import torch.nn as nn

    layers, size = [nn.BatchNorm1d(width), nn.Dropout(0.3)], width
    for h in hidden:
        layers += [nn.Linear(size, h), nn.ReLU(), nn.Dropout(0.3)]
        size = h
    return nn.Sequential(*layers, nn.Linear(size, len(ANSWERS)))


def pair_input(a, b):
    # What the head sees for a pair: both feature vectors, their difference and their product.
    import torch

    return torch.cat([a, b, (a - b).abs(), a * b], 1)


class Selector:
    def __init__(self, checkpoint: Path = config.SELECTOR_WEIGHTS):
        import torch

        self.torch = torch
        self.dev = device()
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.mean, self.std = ck["mean"].to(self.dev), ck["std"].to(self.dev)
        self.backbone = load_backbone(self.dev)
        self.head = make_head(self.mean.shape[1] * 4, ck["hidden"]).to(self.dev).eval()
        self.head.load_state_dict(ck["state"])

    def filter(self, shots: list[Shot]) -> tuple[list[Shot], list[dict]]:
        if not shots:
            return [], []
        torch = self.torch
        frames = np.stack([_load_frame(s.frame) for s in shots])
        feats = (backbone_features(self.backbone, frames, self.dev) - self.mean) / self.std

        def decide(held: int, i: int) -> tuple[str, list[float] | None]:
            # The trained model saw few slides caught part-way through a build and calls most
            # of them new, so a build screen that only added to the held view is settled here.
            if shots[i].build and added_only(frames[held], frames[i]):
                return SAME, None
            with torch.no_grad():
                logits = self.head(pair_input(feats[held : held + 1], feats[i : i + 1]))
            probs = torch.softmax(logits, 1)[0].cpu().tolist()
            return ANSWERS[int(np.argmax(probs))], [round(p, 3) for p in probs]

        return walk(shots, decide)
