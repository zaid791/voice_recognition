"""Experiments #1 and #2 (P2): augmentation, silence removal, excerpt length, normalization.

Every run uses the same model (SimpleCNN), split, optimizer and seed as the
baseline and changes exactly ONE preprocessing setting, so differences come
from that setting only. The baseline is: 3 s clips, silence removed,
per-clip normalization, no augmentation.

Prerequisite (all data variants):
    python -m src.preprocessing.preprocess variants

Run from the repository root:
    python -m src.preprocessing.experiments              # all runs
    python -m src.preprocessing.experiments --only 1     # only experiment #1
    python -m src.preprocessing.experiments --epochs 10  # quicker

Output: results/p2_experiments.csv (one row per run and part) and the models in
models/p2_*.pt. P4's experiment runner can reuse ``CONFIGS``.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.model.train import run

BASE = dict(clip_sec=3.0, silence=True, norm="clip", augment="none")

# (experiment, run name, changes against BASE)
CONFIGS = [
    (0, "baseline", {}),
    # 1: augmentation + silence removal
    (1, "aug_noise", {"augment": "noise"}),
    (1, "aug_shift", {"augment": "shift"}),
    (1, "aug_specaug", {"augment": "specaug"}),
    (1, "aug_mixup", {"augment": "mixup"}),
    (1, "aug_all", {"augment": "noise,shift,specaug,mixup"}),
    (1, "silence_kept", {"silence": False}),
    # 2: excerpt length + input normalization
    (2, "len_1s", {"clip_sec": 1.0}),
    (2, "len_2s", {"clip_sec": 2.0}),
    (2, "len_5s", {"clip_sec": 5.0}),
    (2, "norm_global", {"norm": "global"}),
    (2, "norm_global_band", {"norm": "global_band"}),
    (2, "norm_none", {"norm": "none"}),
]

OUT = Path("results/p2_experiments.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--only", type=int, choices=[1, 2], help="run only experiment 1 or 2 (+ baseline)")
    a = ap.parse_args()

    OUT.parent.mkdir(exist_ok=True)
    rows = []
    for exp, name, change in CONFIGS:
        if a.only and exp not in (0, a.only):
            continue
        cfg = {**BASE, **change}
        print(f"=== #{exp} {name}: {cfg}", flush=True)
        res = run(epochs=a.epochs, name=f"p2_{name}", verbose=False, **cfg)
        for part, r in res.iterrows():
            rows.append({"experiment": exp, "run": name, **cfg, "part": part, **r.to_dict()})
        print(res.round(3).to_string(), flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)  # save after every run
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
