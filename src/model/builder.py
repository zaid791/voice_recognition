"""Config-driven CNN factory for P3 architecture experiments."""
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.model.blocks import BLOCK_TYPES, NORM_MODES, make_activation, make_block
from src.model.init_weights import INIT_MODES, apply_init
from src.model.transfer import build_transfer_model, is_transfer_config

REQUIRED_KEYS = (
    "name", "n_blocks", "channels", "norm", "block_type",
    "dropout", "activation", "init",
)


def load_config(path) -> dict:
    path = Path(path)
    with path.open() as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    if not is_transfer_config(cfg):  # P4 transfer configs (configs/transfer) have other keys
        validate_config(cfg)
    cfg.setdefault("input_shape", [1, 64, 188])
    cfg.setdefault("n_classes", 2)
    return cfg


def validate_config(cfg: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"config missing keys: {missing}")
    channels = list(cfg["channels"])
    n_blocks = int(cfg["n_blocks"])
    if len(channels) != n_blocks:
        raise ValueError(f"len(channels)={len(channels)} must equal n_blocks={n_blocks}")
    if cfg["norm"] not in NORM_MODES:
        raise ValueError(f"norm must be one of {NORM_MODES}")
    if cfg["block_type"] not in BLOCK_TYPES:
        raise ValueError(f"block_type must be one of {BLOCK_TYPES}")
    if cfg["activation"] not in ("relu", "sigmoid"):
        raise ValueError("activation must be 'relu' or 'sigmoid'")
    if cfg["init"] not in INIT_MODES:
        raise ValueError(f"init must be one of {INIT_MODES}")
    if not (0.0 <= float(cfg["dropout"]) < 1.0):
        raise ValueError("dropout must be in [0, 1)")


class ConfigCNN(nn.Module):
    """CNN built from a P3 architecture config."""

    def __init__(self, cfg: dict):
        super().__init__()
        validate_config(cfg)
        self.cfg = dict(cfg)
        input_shape = tuple(cfg.get("input_shape", [1, 64, 188]))
        n_classes = int(cfg.get("n_classes", 2))
        channels = list(cfg["channels"])
        in_ch = int(input_shape[0])
        blocks = []
        for out_ch in channels:
            blocks.append(make_block(
                cfg["block_type"], in_ch, int(out_ch),
                cfg["norm"], cfg["activation"], float(cfg["dropout"]),
            ))
            in_ch = int(out_ch)
        self.features = nn.Sequential(*blocks)
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, *input_shape)).reshape(1, -1).shape[1]
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(float(cfg["dropout"])) if float(cfg["dropout"]) > 0 else nn.Identity(),
            nn.Linear(n_flat, 128),
            make_activation(cfg["activation"]),
            nn.Linear(128, n_classes),
        )
        apply_init(self, cfg["init"])

    def forward(self, x):
        return self.head(self.features(x))


def build_model(cfg: dict) -> nn.Module:
    """Build a ConfigCNN (or a pretrained transfer model, P4) from a loaded config dict."""
    if is_transfer_config(cfg):
        return build_transfer_model(cfg)
    return ConfigCNN(cfg)


def build_model_from_path(path) -> ConfigCNN:
    return build_model(load_config(path))
