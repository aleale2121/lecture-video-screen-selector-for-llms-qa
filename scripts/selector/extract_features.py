"""Run every stored screen once through the frozen ViT-B/16 and save its feature vector."""

import time

import numpy as np
import torch
from common import FEATURES, PAIRS, frames_of, read_jsonl

from lectureprep.wrapper.screens.selector import backbone_features, load_backbone

dev = "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    backbone = load_backbone(dev)
    lectures = sorted({p["lecture"] for p in read_jsonl(PAIRS)})
    feats, names, index, started = [], [], [], time.time()
    for lecture in lectures:
        frames = frames_of(lecture).astype(np.float32) / 255
        feats.append(backbone_features(backbone, frames, dev).cpu().numpy())
        names += [lecture] * len(frames)
        index += list(range(len(frames)))
    feats = np.concatenate(feats).astype(np.float16)
    np.savez(FEATURES, feats=feats, lecture=np.array(names), index=np.array(index))
    print(f"{len(feats)} screens, {feats.shape[1]} numbers each, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
