"""Train the selector's head on the stored features, once per seed, and keep the run that is
best on the validation videos."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import FEATURES, PAIRS, read_jsonl, score

from lectureprep import config
from lectureprep.wrapper.screens.selector import ANSWERS, make_head, pair_input

HIDDEN = (1024, 512)
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def load():
    """The pairs, the normalised features of every screen, and each pair's two rows in them."""
    pairs = read_jsonl(PAIRS)
    z = np.load(FEATURES)
    row = {
        (str(lec), int(i)): k
        for k, (lec, i) in enumerate(zip(z["lecture"], z["index"], strict=True))
    }
    feats = torch.from_numpy(z["feats"].astype(np.float32))
    mean, std = feats.mean(0, keepdim=True), feats.std(0, keepdim=True) + 1e-6
    a = np.array([row[(p["lecture"], p["a"])] for p in pairs])
    b = np.array([row[(p["lecture"], p["b"])] for p in pairs])
    return pairs, (feats - mean) / std, a, b, np.array([p["y"] for p in pairs]), mean, std


def inputs(feats, a, b, idx):
    return pair_input(feats[a[idx]].to(dev), feats[b[idx]].to(dev))


def predict(model, feats, a, b, idx) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return F.softmax(model(inputs(feats, a, b, idx)), 1).cpu().numpy()


def train(feats, a, b, y, tr, va, epochs: int, seed: int):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_head(feats.shape[1] * 4, HIDDEN).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 5e-4, weight_decay=1e-2)
    # The three answers are unequal in number; the loss weights soften that.
    count = np.bincount(y[tr], minlength=3)
    weight = torch.tensor((count.sum() / (3 * count)) ** 0.5, dtype=torch.float32, device=dev)
    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        order = rng.permutation(tr)
        for s in range(0, len(order), 256):
            i = order[s : s + 256]
            target = torch.from_numpy(y[i]).to(dev)
            loss = F.cross_entropy(model(inputs(feats, a, b, i)), target, weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        _, f1 = score(y[va], predict(model, feats, a, b, va))
        if f1 > best:
            best, state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="*", default=[28, 29, 30, 31, 32])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--out", type=Path, default=config.SELECTOR_WEIGHTS)
    args = parser.parse_args()

    pairs, feats, a, b, y, mean, std = load()
    part = np.array([p["part"] for p in pairs])
    # The extra pairs with a person as the held screen are for training only.
    extra = np.array([p.get("extra", False) for p in pairs])
    tr = np.where(part == "train")[0]
    va, m3av, lpm = (np.where((part == k) & ~extra)[0] for k in ("val", "test", "test_lpm"))
    runs = []
    for seed in args.seeds:
        model, val_f1 = train(feats, a, b, y, tr, va, args.epochs, seed)
        acc_m3av, _ = score(y[m3av], predict(model, feats, a, b, m3av))
        acc_lpm, _ = score(y[lpm], predict(model, feats, a, b, lpm))
        runs.append((val_f1, seed, model, acc_m3av, acc_lpm))
        print(
            f"seed {seed}: validation macro-F1 {val_f1:.4f}, test pairs right "
            f"M3AV {acc_m3av:.4f}, LPM {acc_lpm:.4f}",
            flush=True,
        )
    for name, k in (("M3AV", 3), ("LPM", 4)):
        v = np.array([r[k] for r in runs])
        print(f"{name} test pairs right: mean {v.mean():.4f}, range {v.min():.4f} to {v.max():.4f}")
    _, seed, model, _, _ = max(runs, key=lambda r: r[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": model.state_dict(), "names": ANSWERS, "mean": mean, "std": std, "hidden": HIDDEN},
        args.out,
    )
    print(f"best on validation: seed {seed} -> {args.out}")


if __name__ == "__main__":
    main()
