"""Load a trained P3 (or baseline) checkpoint for the interactive demo."""
from pathlib import Path

import torch

from src.model.builder import build_model
from src.model.cnn import SimpleCNN


def load_model_for_demo(checkpoint, config: dict | None = None, device="cpu"):
    """Return model.eval() from a .pt checkpoint.

    If the checkpoint stores ``arch_config``, that wins. Otherwise pass ``config``
    for a ConfigCNN, or omit both to rebuild SimpleCNN from ``input_shape``.
    """
    path = Path(checkpoint)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    input_shape = tuple(ckpt.get("input_shape", (1, 64, 188)))
    arch = ckpt.get("arch_config") or config
    if arch is not None:
        cfg = dict(arch)
        cfg["input_shape"] = list(input_shape)
        model = build_model(cfg)
    else:
        model = SimpleCNN(input_shape=input_shape)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model
