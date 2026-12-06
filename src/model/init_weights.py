"""Weight initialization helpers for P3 architecture ablations."""
import torch.nn as nn

INIT_MODES = ("xavier", "he", "uniform")


def apply_init(module: nn.Module, mode: str) -> None:
    """Initialize Conv2d / Linear weights in-place; biases to 0."""
    mode = mode.lower()
    if mode not in INIT_MODES:
        raise ValueError(f"unknown init {mode!r}; expected one of {INIT_MODES}")

    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if mode == "xavier":
                nn.init.xavier_uniform_(m.weight)
            elif mode == "he":
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            else:  # uniform
                nn.init.uniform_(m.weight, -0.1, 0.1)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
