"""Forward-pass smoke test for all P3 architecture configs / knob combos.

Run from repo root:
    python scripts/smoke_arch.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.builder import build_model, load_config  # noqa: E402

CONFIG_DIR = ROOT / "configs" / "architecture"


def _check(model: torch.nn.Module, name: str) -> None:
    y = model(torch.randn(2, 1, 64, 188))
    assert y.shape == (2, 2), f"{name}: expected (2, 2), got {tuple(y.shape)}"
    print(f"ok  {name}")


def test_yaml_configs() -> None:
    paths = sorted(CONFIG_DIR.glob("*.yaml"))
    assert paths, f"no yaml configs in {CONFIG_DIR}"
    for path in paths:
        _check(build_model(load_config(path)), path.name)


def test_knob_matrix() -> None:
    """Cover graded enums without training."""
    norms = ("none", "bn_relu", "relu_bn")
    blocks = ("plain", "residual")
    acts = ("relu", "sigmoid")
    inits = ("xavier", "he", "uniform")
    drops = (0.0, 0.25)
    for norm, block_type, activation, init, dropout in itertools.product(
        norms, blocks, acts, inits, drops
    ):
        cfg = {
            "name": f"{block_type}_{norm}_{activation}_{init}_d{dropout}",
            "input_shape": [1, 64, 188],
            "n_classes": 2,
            "n_blocks": 2,
            "channels": [16, 32],
            "norm": norm,
            "block_type": block_type,
            "dropout": dropout,
            "activation": activation,
            "init": init,
        }
        _check(build_model(cfg), cfg["name"])


if __name__ == "__main__":
    test_yaml_configs()
    test_knob_matrix()
    print("all architecture smoke tests passed")
