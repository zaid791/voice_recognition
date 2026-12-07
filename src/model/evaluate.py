"""Evaluate a saved checkpoint: scores, EER and the threshold chosen on validation.

Every checkpoint written by src/model/train.py stores its architecture and data
options (clip length, silence, input normalization, global stats), so it can be
evaluated without knowing how it was trained.

    python -m src.model.evaluate models/depth_4.pt

Output: metrics on train / val / test at threshold 0.5 (= argmax) and at the
EER threshold of the validation set.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.model.dataset import SpectrogramDataset, load_index
from src.model.load_demo import load_model_for_demo
from src.model.metrics import compute_eer, metrics_at_threshold
from src.model.split import PARTS, get_split
from src.preprocessing.preprocess import CLIP_SEC, variant_dirs


def load_checkpoint(path, device="cpu"):
    """``(model in eval mode, checkpoint dict)``."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    return load_model_for_demo(path, device=device), ckpt


def eval_datasets(ckpt: dict) -> dict:
    """train / val / test SpectrogramDatasets (no augmentation) matching a checkpoint."""
    cfg = ckpt.get("config", {})
    _, spec_dir = variant_dirs("data", cfg.get("clip_sec", CLIP_SEC), cfg.get("silence", True))
    index = load_index(spec_dir)
    split = get_split()
    return {p: SpectrogramDataset(index[index["recording"].isin(split[p])], spec_dir,
                                  cfg.get("norm", "clip"), ckpt.get("norm_stats"))
            for p in PARTS}


@torch.no_grad()
def predict_scores(model, loader, device="cpu"):
    """``(labels, p(class 1))`` for every clip of a loader."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def scores_for(model, datasets: dict, device="cpu") -> dict:
    """part -> (labels, scores)."""
    return {p: predict_scores(model, DataLoader(ds, batch_size=64), device)
            for p, ds in datasets.items()}


def threshold_report(scores: dict) -> tuple[pd.DataFrame, float]:
    """Metrics per part at 0.5 and at the validation EER threshold.

    Returns ``(table, threshold)``; the table has a MultiIndex (threshold rule, part).
    """
    _, thr = compute_eer(*scores["val"])
    rows = {}
    for rule, t in (("argmax (0.5)", 0.5), ("val EER", thr)):
        for p, (y, s) in scores.items():
            rows[(rule, p)] = {"threshold": t, **metrics_at_threshold(y, s, t)}
    return pd.DataFrame(rows).T, thr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    model, ckpt = load_checkpoint(a.checkpoint, a.device)
    table, thr = threshold_report(scores_for(model, eval_datasets(ckpt), a.device))
    print(f"validation EER threshold: {thr:.3f}")
    print(table.astype(float).round(3).to_string())


if __name__ == "__main__":
    main()
