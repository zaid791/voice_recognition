"""Train a CNN on mel spectrograms and evaluate it.

Prerequisite: spectrograms exist
    python -m src.preprocessing.preprocess all

Run from the repo root:
    python -m src.model.train
    python -m src.model.train --epochs 30 --lr 1e-3
    python -m src.model.train --config configs/architecture/baseline_plain.yaml

    Preprocessing options (experiments #1 and #2, see src/preprocessing):
    --clip-sec 2 --keep-silence   use data/spectrograms_2s_keepsil (build it first:
                                  python -m src.preprocessing.preprocess variants)
    --norm clip|global|global_band|none          input normalization
    --augment none|noise,shift,specaug,mixup     training-set augmentation
    --name exp1_noise                            file name of the saved model
    --config path.yaml                           P3 architecture config (else SimpleCNN)

Output:
    models/<name>.pt          weights of the epoch with the best val macro F1
    models/<name>_history.csv loss and metrics per epoch (default: models/history.csv)
    results/p3_architectures.csv   appended when --config is used
    printed table: macro F1, FAR, FRR on train / val / test
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.model.builder import build_model, load_config
from src.model.cnn import SimpleCNN
from src.model.dataset import NORMS, SpectrogramDataset, compute_norm_stats, load_index
from src.model.metrics import compute_metrics
from src.model.split import PARTS, get_split
from src.model.utils import SEED, set_seed
from src.preprocessing.augment import Augmenter, mixup_batch, mixup_loss
from src.preprocessing.preprocess import CLIP_SEC, variant_dirs

MODEL_DIR = Path("models")
P3_RESULTS = Path("results/p3_architectures.csv")
P3_CSV_COLUMNS = [
    "run_id", "n_blocks", "channels", "norm", "block_type", "dropout",
    "activation", "init", "best_val_macro_f1", "test_macro_f1", "test_far",
    "test_frr", "epochs", "seed",
]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, preds = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(preds).numpy()


def evaluate(model, loaders, device) -> pd.DataFrame:
    return pd.DataFrame(
        {p: compute_metrics(*predict(model, loaders[p], device)) for p in loaders}
    ).T


def append_p3_result(arch_cfg: dict, result: pd.DataFrame, epochs: int, best_val_f1: float) -> None:
    """Append one architecture run to results/p3_architectures.csv."""
    row = {
        "run_id": arch_cfg["name"],
        "n_blocks": arch_cfg["n_blocks"],
        "channels": ",".join(str(c) for c in arch_cfg["channels"]),
        "norm": arch_cfg["norm"],
        "block_type": arch_cfg["block_type"],
        "dropout": arch_cfg["dropout"],
        "activation": arch_cfg["activation"],
        "init": arch_cfg["init"],
        "best_val_macro_f1": best_val_f1,
        "test_macro_f1": float(result.loc["test", "macro_f1"]),
        "test_far": float(result.loc["test", "FAR"]),
        "test_frr": float(result.loc["test", "FRR"]),
        "epochs": epochs,
        "seed": SEED,
    }
    P3_RESULTS.parent.mkdir(exist_ok=True)
    df = pd.DataFrame([row], columns=P3_CSV_COLUMNS)
    if P3_RESULTS.exists():
        prev = pd.read_csv(P3_RESULTS)
        # replace prior row with the same run_id so re-runs stay tidy
        prev = prev[prev["run_id"] != row["run_id"]]
        df = pd.concat([prev, df], ignore_index=True)
    df.to_csv(P3_RESULTS, index=False)


def run(epochs=30, batch_size=16, lr=1e-3, device="cpu", clip_sec=CLIP_SEC, silence=True,
        norm="clip", augment="none", name="simple_cnn", verbose=True,
        arch_cfg: dict | None = None) -> pd.DataFrame:
    """Train one configuration and return its metrics (rows: train/val/test).
    Can be called from a notebook or an experiment runner."""
    set_seed(SEED)
    device = torch.device(device)
    log = print if verbose else (lambda *a, **k: None)

    _, spec_dir = variant_dirs("data", clip_sec, silence)
    if not (spec_dir / "index.csv").exists():
        raise FileNotFoundError(f"{spec_dir} missing - run: python -m src.preprocessing.preprocess "
                                f"all --clip-sec {clip_sec:g}{'' if silence else ' --keep-silence'}")
    index = load_index(spec_dir)
    split = get_split()
    parts = {p: index[index["recording"].isin(split[p])] for p in PARTS}
    stats = compute_norm_stats(parts["train"], spec_dir) if norm.startswith("global") else None
    aug = Augmenter.from_string(augment)
    datasets = {p: SpectrogramDataset(parts[p], spec_dir, norm, stats,
                                      augment=aug if p == "train" else None) for p in PARTS}
    # evaluation on the training set always without augmentation
    train_eval = SpectrogramDataset(parts["train"], spec_dir, norm, stats)
    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, generator=g)
    eval_loaders = {"train": DataLoader(train_eval, batch_size=64),
                    "val": DataLoader(datasets["val"], batch_size=64),
                    "test": DataLoader(datasets["test"], batch_size=64)}
    log(f"data {spec_dir}  norm {norm}  augment {aug}")
    for p in PARTS:
        log(f"{p:5s}: {len(datasets[p]):4d} clips, class counts {np.bincount(datasets[p].labels, minlength=2)}")

    input_shape = tuple(datasets["val"][0][0].shape)
    if arch_cfg is not None:
        cfg = dict(arch_cfg)
        cfg["input_shape"] = list(input_shape)
        if name == "simple_cnn":
            name = cfg["name"]
        model = build_model(cfg).to(device)
        log(f"architecture {cfg['name']}  blocks={cfg['n_blocks']}  "
            f"channels={cfg['channels']}  norm={cfg['norm']}  "
            f"block_type={cfg['block_type']}  dropout={cfg['dropout']}  "
            f"activation={cfg['activation']}  init={cfg['init']}")
    else:
        cfg = None
        model = SimpleCNN(input_shape=input_shape).to(device)

    # class weights against imbalance (fewer class-1 clips)
    counts = np.bincount(datasets["train"].labels, minlength=2)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    MODEL_DIR.mkdir(exist_ok=True)
    ckpt_path = MODEL_DIR / f"{name}.pt"
    best_f1, history = -1.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            if aug.mixup:
                x, y_a, y_b, lam = mixup_batch(x, y, aug.mixup_alpha)
                loss = mixup_loss(criterion, model(x), y_a, y_b, lam)
            else:
                loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        train_loss = total / len(datasets["train"])
        tr = compute_metrics(*predict(model, eval_loaders["train"], device))
        va = compute_metrics(*predict(model, eval_loaders["val"], device))
        history.append({"epoch": epoch, "train_loss": train_loss,
                        **{f"train_{k}": v for k, v in tr.items()},
                        **{f"val_{k}": v for k, v in va.items()}})
        log(f"epoch {epoch:3d}  loss {train_loss:.4f}  "
            f"train F1 {tr['macro_f1']:.3f}  val F1 {va['macro_f1']:.3f}  "
            f"val FAR {va['FAR']:.3f}  val FRR {va['FRR']:.3f}")
        if va["macro_f1"] > best_f1:
            best_f1 = va["macro_f1"]
            torch.save({"state_dict": model.state_dict(), "input_shape": input_shape,
                        "epoch": epoch, "config": {"clip_sec": clip_sec, "silence": silence,
                                                   "norm": norm, "augment": str(aug)},
                        "arch_config": cfg, "norm_stats": stats}, ckpt_path)

    hist_path = MODEL_DIR / ("history.csv" if name == "simple_cnn" else f"{name}_history.csv")
    pd.DataFrame(history).to_csv(hist_path, index=False)

    ckpt = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    result = evaluate(model, eval_loaders, device)
    result["best_epoch"] = ckpt["epoch"]
    log(f"\nbest model (epoch {ckpt['epoch']}) -> {ckpt_path}")
    log(result.round(3).to_string())
    if cfg is not None:
        append_p3_result(cfg, result, epochs, best_f1)
        log(f"appended architecture metrics -> {P3_RESULTS}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cpu", help="cpu is fully reproducible")
    ap.add_argument("--clip-sec", type=float, default=CLIP_SEC)
    ap.add_argument("--keep-silence", action="store_true")
    ap.add_argument("--norm", default="clip", choices=NORMS)
    ap.add_argument("--augment", default="none", help="none or e.g. noise,shift,specaug,mixup")
    ap.add_argument("--name", default="simple_cnn")
    ap.add_argument("--config", default=None,
                    help="P3 architecture YAML; if omitted, trains SimpleCNN baseline")
    a = ap.parse_args()
    arch_cfg = load_config(a.config) if a.config else None
    run(a.epochs, a.batch_size, a.lr, a.device, a.clip_sec, not a.keep_silence,
        a.norm, a.augment, a.name, arch_cfg=arch_cfg)


if __name__ == "__main__":
    main()
