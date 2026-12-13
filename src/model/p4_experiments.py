"""P4 experiment runner: trains a list of configurations and evaluates each one
with the threshold metrics of src/model/evaluate.py.

All runs use the same data (3 s clips, silence removed, per-clip normalization,
no augmentation), the same split and seed 42, and the best P3 architecture
(``configs/architecture/depth_4.yaml``) unless a run says otherwise. Every run
trains for the same number of epochs, so results are directly comparable.

    python -m src.model.p4_experiments --list
    python -m src.model.p4_experiments --group optim          # technique #4
    python -m src.model.p4_experiments --group optim --only adam_cosine
    python -m src.model.p4_experiments --group optim --epochs 5   # quick check

Output: results/p4_experiments.csv, one row per (run, threshold rule, part).
A re-run replaces the rows of the same run, other runs are kept.
Models: models/p4_<run>.pt and models/p4_<run>_history.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.model.builder import load_config
from src.model.evaluate import eval_datasets, load_checkpoint, scores_for, threshold_report
from src.model.train import MODEL_DIR, run
from src.model.utils import SEED

RESULTS = Path("results/p4_experiments.csv")
ARCH_DIR = Path("configs/architecture")  # "transfer/x" -> configs/transfer/x.yaml
DEFAULT_ARCH = "depth_4"

# group -> run name -> options of src.model.train.run (+ "arch")
GROUPS = {
    # technique #4: optimizer, learning-rate schedule, weight decay.
    # Reference: Adam, lr 1e-3, no schedule, no weight decay (as in P2 / P3).
    "optim": {
        "adam":           dict(optimizer="adam", lr=1e-3),
        "sgd_lr1e-2":     dict(optimizer="sgd", lr=1e-2, momentum=0.9),
        "sgd_lr1e-3":     dict(optimizer="sgd", lr=1e-3, momentum=0.9),
        "adam_wd1e-4":    dict(optimizer="adam", lr=1e-3, weight_decay=1e-4),
        "adamw_wd1e-2":   dict(optimizer="adamw", lr=1e-3, weight_decay=1e-2),
        "adam_step":      dict(optimizer="adam", lr=1e-3, scheduler="step"),
        "adam_cosine":    dict(optimizer="adam", lr=1e-3, scheduler="cosine"),
        "adam_plateau":   dict(optimizer="adam", lr=1e-3, scheduler="plateau"),
    },
    # technique #8: models with dropout for MC dropout (src/model/mc_dropout.py).
    # Also re-checks the P3 dropout runs, which had only 5 epochs.
    "mcdropout": {
        "mcd_dropout_01":  dict(arch="depth_4_dropout_01"),
        "mcd_dropout_025": dict(arch="dropout_025_plain"),
    },
    # technique #10: ImageNet-pretrained ResNet18 (src/model/transfer.py)
    "transfer": {
        "resnet18_frozen":   dict(arch="transfer/resnet18_frozen", lr=1e-3),
        "resnet18_finetune": dict(arch="transfer/resnet18_finetune", lr=1e-4),
        "resnet18_scratch":  dict(arch="transfer/resnet18_scratch", lr=1e-3),
    },
    # final model: best CNN so far (depth_4 + dropout 0.1) trained with the
    # augmentations of P2 (#1); on the final split class-0 recordings from the
    # same channels as class 1 make the task harder, augmentation should help
    # the model generalise to new voices and to the live microphone.
    "augment": {
        "aug_shift":         dict(arch="depth_4_dropout_01", augment="shift"),
        "aug_shift_specaug": dict(arch="depth_4_dropout_01", augment="shift,specaug"),
        "aug_noise_shift":   dict(arch="depth_4_dropout_01", augment="noise,shift"),
    },
}

COLUMNS = ["group", "run", "arch", "optimizer", "lr", "momentum", "weight_decay", "scheduler",
           "epochs", "best_epoch", "seed", "rule", "part", "threshold",
           "macro_f1", "FAR", "FRR", "accuracy", "EER", "AUC"]


def _config_path(arch: str) -> Path:
    if arch.startswith("transfer/"):
        return Path("configs") / f"{arch}.yaml"
    return ARCH_DIR / f"{arch}.yaml"


def run_one(group: str, name: str, opts: dict, epochs: int, device="cpu") -> pd.DataFrame:
    """Train one P4 run, evaluate it at 0.5 and at the val EER threshold."""
    opts = dict(opts)
    arch = opts.pop("arch", DEFAULT_ARCH)
    model_name = f"p4_{name}"
    run(epochs=epochs, device=device, name=model_name, arch_cfg=load_config(_config_path(arch)),
        log_p3=False, **opts)
    model, ckpt = load_checkpoint(MODEL_DIR / f"{model_name}.pt", device)
    table, _ = threshold_report(scores_for(model, eval_datasets(ckpt), device))
    table = table.reset_index(names=["rule", "part"])
    meta = {"group": group, "run": name, "arch": arch, "optimizer": opts.get("optimizer", "adam"),
            "lr": opts.get("lr", 1e-3), "momentum": opts.get("momentum", 0.9) if opts.get("optimizer") == "sgd" else None,
            "weight_decay": opts.get("weight_decay", 0.0), "scheduler": opts.get("scheduler", "none"),
            "epochs": epochs, "best_epoch": ckpt["epoch"], "seed": SEED}
    for k, v in meta.items():
        table[k] = v
    return table[COLUMNS]


def save(rows: pd.DataFrame) -> None:
    """Write rows to RESULTS, replacing earlier rows of the same runs."""
    RESULTS.parent.mkdir(exist_ok=True)
    if RESULTS.exists():
        prev = pd.read_csv(RESULTS)
        prev = prev[~prev["run"].isin(rows["run"].unique())]
        rows = pd.concat([prev, rows], ignore_index=True)
    rows.to_csv(RESULTS, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", choices=sorted(GROUPS))
    ap.add_argument("--only", nargs="+", help="run only these run names of the group")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.group:
        for g, runs in GROUPS.items():
            print(f"{g}:")
            for n, o in runs.items():
                print(f"  {n:16s} {o}")
        return
    for name, opts in GROUPS[a.group].items():
        if a.only and name not in a.only:
            continue
        print(f"\n=== {a.group}: {name} ===")
        save(run_one(a.group, name, opts, a.epochs, a.device))
        print(f"saved -> {RESULTS}")


if __name__ == "__main__":
    main()
