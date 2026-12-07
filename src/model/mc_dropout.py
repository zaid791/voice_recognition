"""Monte Carlo dropout for uncertainty measurement (technique #8).

Normally dropout is switched off at test time. With MC dropout it stays ON and
the same clip is passed through the network T times; every pass drops different
neurons, so the T predictions differ. Their spread is a measure of how unsure
the model is (Gal & Ghahramani, 2016).

For every clip we compute from the T values of p(class 1):

* ``mean``     average probability -> used for the decision instead of one pass
* ``std``      standard deviation of the T probabilities
* ``entropy``  predictive entropy of the mean probability (total uncertainty)
* ``mi``       mutual information = entropy - mean entropy of the single passes
               (the part of the uncertainty that comes from the model / weights)

Use at the door: if the uncertainty is high, the intercom can ask the person to
speak again instead of deciding. ``rejection_curve`` shows how the error rate
drops when the most uncertain clips are not decided.

Only Dropout layers are put into training mode; BatchNorm keeps its running
statistics (otherwise every pass would use batch statistics).

    python -m src.model.mc_dropout models/p4_mcd_dropout_01.pt --passes 30

Output: results/p4_mc_dropout.csv (summary per part).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.model.evaluate import eval_datasets, load_checkpoint, predict_scores
from src.model.metrics import compute_eer, metrics_at_threshold
from src.model.utils import SEED, set_seed

RESULTS = Path("results/p4_mc_dropout.csv")
DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)


def enable_mc_dropout(model: nn.Module) -> int:
    """model.eval() but with all dropout layers in training mode. Returns their count."""
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, DROPOUT_TYPES) and m.p > 0:
            m.train()
            n += 1
    return n


def _entropy(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


@torch.no_grad()
def mc_predict(model, loader, passes=30, device="cpu") -> pd.DataFrame:
    """One row per clip: label, deterministic score, MC mean / std / entropy / mi."""
    y, det = predict_scores(model, loader, device)  # dropout off
    if enable_mc_dropout(model) == 0:
        raise ValueError("the model has no dropout layer - MC dropout needs dropout > 0")
    runs = []
    for _ in range(passes):
        ps = [torch.softmax(model(x.to(device)), 1)[:, 1].cpu() for x, _ in loader]
        runs.append(torch.cat(ps).numpy())
    model.eval()
    runs = np.stack(runs)  # (passes, clips)
    mean = runs.mean(0)
    return pd.DataFrame({"label": y, "score_det": det, "mean": mean, "std": runs.std(0),
                         "entropy": _entropy(mean), "mi": _entropy(mean) - _entropy(runs).mean(0)})


def rejection_curve(df: pd.DataFrame, threshold: float, by="entropy",
                    fractions=np.linspace(0, 0.5, 11)) -> pd.DataFrame:
    """Error rate, FAR and FRR on the clips that remain when the ``fraction``
    most uncertain clips (by ``by``) are left undecided."""
    order = df.sort_values(by).reset_index(drop=True)
    rows = []
    for f in fractions:
        kept = order.iloc[: int(round(len(order) * (1 - f)))]
        m = metrics_at_threshold(kept["label"], kept["mean"], threshold)
        rows.append({"rejected": f, "clips": len(kept), "error": 1 - m["accuracy"],
                     "FAR": m["FAR"], "FRR": m["FRR"], "macro_f1": m["macro_f1"]})
    return pd.DataFrame(rows)


def summary(clips: dict, threshold: float) -> pd.DataFrame:
    """Per part: deterministic vs MC metrics and how well uncertainty finds errors."""
    rows = []
    for part, df in clips.items():
        det = metrics_at_threshold(df["label"], df["score_det"], threshold)
        mc = metrics_at_threshold(df["label"], df["mean"], threshold)
        wrong = ((df["mean"] >= threshold).astype(int) != df["label"]).to_numpy()
        row = {"part": part, "threshold": threshold}
        row.update({f"det_{k}": det[k] for k in ("macro_f1", "FAR", "FRR", "EER")})
        row.update({f"mc_{k}": mc[k] for k in ("macro_f1", "FAR", "FRR", "EER")})
        for u in ("std", "entropy", "mi"):
            row[f"{u}_correct"] = float(df.loc[~wrong, u].mean())
            row[f"{u}_wrong"] = float(df.loc[wrong, u].mean()) if wrong.any() else float("nan")
            # AUROC of "uncertainty detects a wrong decision" (0.5 = useless)
            row[f"{u}_error_auroc"] = (float(roc_auc_score(wrong, df[u]))
                                       if 0 < wrong.sum() < len(wrong) else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def run_mc(checkpoint, passes=30, device="cpu"):
    """``(clips per part, summary table, threshold)`` for a checkpoint.

    The decision threshold is the EER threshold of the MC mean on validation."""
    set_seed(SEED)
    model, ckpt = load_checkpoint(checkpoint, device)
    clips = {p: mc_predict(model, DataLoader(ds, batch_size=64), passes, device)
             for p, ds in eval_datasets(ckpt).items()}
    _, thr = compute_eer(clips["val"]["label"], clips["val"]["mean"])
    return clips, summary(clips, thr), thr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--passes", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    tables = []
    for c in a.checkpoints:
        clips, table, thr = run_mc(c, a.passes, a.device)
        table.insert(0, "model", Path(c).stem)
        table.insert(1, "passes", a.passes)
        tables.append(table)
        print(f"\n{Path(c).stem}  (threshold {thr:.3f}, {a.passes} passes)")
        print(table.drop(columns=["model", "passes"]).round(3).T.to_string())
        print("\nrejection curve (test):")
        print(rejection_curve(clips["test"], thr).round(3).to_string(index=False))
    new = pd.concat(tables, ignore_index=True)
    if RESULTS.exists():
        prev = pd.read_csv(RESULTS)
        new = pd.concat([prev[~prev["model"].isin(new["model"])], new], ignore_index=True)
    RESULTS.parent.mkdir(exist_ok=True)
    new.to_csv(RESULTS, index=False)
    print(f"\nsaved -> {RESULTS}")


if __name__ == "__main__":
    main()
