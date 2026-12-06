"""Run P3 architecture ablation waves (one technique axis at a time).

Examples (repo root, venv active):
    python scripts/run_p3_ablations.py --wave A --epochs 30
    python scripts/run_p3_ablations.py --wave B --epochs 30
    python scripts/run_p3_ablations.py --list
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.train import run  # noqa: E402
from src.model.builder import load_config  # noqa: E402

ARCH = ROOT / "configs" / "architecture"

# Thin grids from P3_AGENT_PLAN.md — change one axis per wave.
# Each wave only lists configs unique to that axis so re-runs do not
# overwrite a longer promoted run (e.g. depth_3 @ 30 epochs) in the CSV.
# Compare against the prior wave's best row already in results/p3_architectures.csv.
WAVES = {
    "A": [  # #3 depth / width
        "baseline_plain.yaml",
        "depth_3.yaml",
        "depth_4.yaml",
        "width_32_64_128.yaml",
    ],
    "B": [  # #5 BN placement — compare to depth_3 (norm=none) from wave A
        "bn_relu.yaml",
        "relu_bn.yaml",
    ],
    "C": [  # #6 skips — compare to bn_relu (plain) from wave B
        "residual.yaml",
    ],
    "D": [  # #7 dropout — compare to bn_relu (dropout=0) from wave B
        "dropout_025.yaml",
        "dropout_05.yaml",
    ],
    "E": [  # #9 act×init — compare to depth_3 (relu+he) from wave A
        "relu_xavier.yaml",
        "relu_uniform.yaml",
        "sigmoid_xavier.yaml",
        "sigmoid_he.yaml",
        "sigmoid_uniform.yaml",
    ],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wave", choices=sorted(WAVES), help="ablation wave to run")
    ap.add_argument("--list", action="store_true", help="print waves and exit")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--norm", default="clip", help="input normalization (data), not BN")
    ap.add_argument("--augment", default="none")
    a = ap.parse_args()

    if a.list or not a.wave:
        for wave, files in WAVES.items():
            print(f"wave {wave}:")
            for f in files:
                print(f"  {f}")
        if not a.wave:
            return

    for fname in WAVES[a.wave]:
        path = ARCH / fname
        cfg = load_config(path)
        print(f"\n=== wave {a.wave}: {cfg['name']} ({path}) ===\n")
        run(epochs=a.epochs, device=a.device, norm=a.norm, augment=a.augment,
            name=cfg["name"], arch_cfg=cfg)


if __name__ == "__main__":
    main()
