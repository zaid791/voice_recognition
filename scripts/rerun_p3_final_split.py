"""Re-run P3 architecture ablations on the current (final) split.

Preserves the previous CSV at results/p3_architectures_old_split.csv
(must already exist — this script refuses to overwrite that backup).

Usage (repo root, venv active):
    python scripts/rerun_p3_final_split.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.builder import load_config
from src.model.train import run

ARCH = ROOT / "configs" / "architecture"
BACKUP = ROOT / "results" / "p3_architectures_old_split.csv"
CSV = ROOT / "results" / "p3_architectures.csv"

# Match epoch counts from the old-split CSV
JOBS = [
    ("baseline_plain.yaml", 5),
    ("width_32_64_128.yaml", 5),
    ("bn_relu.yaml", 5),
    ("relu_bn.yaml", 5),
    ("dropout_025.yaml", 5),
    ("dropout_05.yaml", 5),
    ("dropout_025_plain.yaml", 5),
    ("relu_xavier.yaml", 5),
    ("relu_uniform.yaml", 5),
    ("sigmoid_xavier.yaml", 5),
    ("sigmoid_he.yaml", 5),
    ("sigmoid_uniform.yaml", 5),
    ("depth_3.yaml", 30),
    ("depth_4.yaml", 30),
    ("residual.yaml", 30),
]


def main() -> None:
    if not BACKUP.exists():
        raise SystemExit(
            f"Missing backup {BACKUP}. Copy the old CSV there before re-running."
        )
    if BACKUP.resolve() == CSV.resolve():
        raise SystemExit("Backup path must differ from the working CSV.")

    print(f"Old CSV backup OK: {BACKUP} ({BACKUP.stat().st_size} bytes)", flush=True)
    print(f"Writing new results to: {CSV}", flush=True)
    print(f"Starting {len(JOBS)} P3 runs on FINAL split\n", flush=True)

    for i, (fname, epochs) in enumerate(JOBS, 1):
        path = ARCH / fname
        cfg = load_config(path)
        print(f"\n===== [{i}/{len(JOBS)}] {cfg['name']} epochs={epochs} =====", flush=True)
        run(
            epochs=epochs,
            device="cpu",
            norm="clip",
            augment="none",
            name=cfg["name"],
            arch_cfg=cfg,
            verbose=True,
        )
        print(f"===== done {cfg['name']} =====", flush=True)

    print("\nALL P3 FINAL-SPLIT RUNS COMPLETE", flush=True)
    print(f"New CSV: {CSV}", flush=True)
    print(f"Old CSV: {BACKUP}", flush=True)


if __name__ == "__main__":
    main()
