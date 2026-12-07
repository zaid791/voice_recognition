"""Reusable CNN blocks for config-driven P3 architectures."""
import torch.nn as nn

NORM_MODES = ("none", "bn_relu", "relu_bn")
ACTIVATIONS = ("relu", "sigmoid")
BLOCK_TYPES = ("plain", "residual")


def make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"unknown activation {name!r}; expected one of {ACTIVATIONS}")


class ConvNormAct(nn.Module):
    """Conv2d plus optional BatchNorm in one of the graded orders."""

    def __init__(self, in_ch: int, out_ch: int, norm: str, activation: str,
                 kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        if norm not in NORM_MODES:
            raise ValueError(f"unknown norm {norm!r}; expected one of {NORM_MODES}")
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=(norm == "none"))
        self.bn = nn.BatchNorm2d(out_ch) if norm != "none" else None
        self.act = make_activation(activation)
        self.norm = norm

    def forward(self, x):
        x = self.conv(x)
        if self.norm == "bn_relu":
            x = self.bn(x)
            return self.act(x)
        if self.norm == "relu_bn":
            x = self.act(x)
            return self.bn(x)
        return self.act(x)


class PlainBlock(nn.Module):
    """Conv → (BN/Act) → Dropout → MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, norm: str, activation: str, dropout: float):
        super().__init__()
        self.body = ConvNormAct(in_ch, out_ch, norm, activation)
        self.drop = nn.Dropout2d(dropout) if dropout and dropout > 0 else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        return self.pool(self.drop(self.body(x)))


class ResidualBlock(nn.Module):
    """Two convs with a skip (1×1 proj if channels change), then Dropout → MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, norm: str, activation: str, dropout: float):
        super().__init__()
        self.conv1 = ConvNormAct(in_ch, out_ch, norm, activation)
        # second conv: apply norm without forcing a final act before the add when possible
        bias = norm == "none"
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=bias)
        self.bn2 = nn.BatchNorm2d(out_ch) if norm != "none" else None
        self.act = make_activation(activation)
        self.norm = norm
        self.proj = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.drop = nn.Dropout2d(dropout) if dropout and dropout > 0 else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        identity = self.proj(x)
        out = self.conv1(x)
        out = self.conv2(out)
        if self.bn2 is not None:
            if self.norm == "bn_relu":
                out = self.bn2(out)
            elif self.norm == "relu_bn":
                out = self.act(out)
                out = self.bn2(out)
        out = out + identity
        out = self.act(out)
        return self.pool(self.drop(out))


def make_block(block_type: str, in_ch: int, out_ch: int, norm: str,
               activation: str, dropout: float) -> nn.Module:
    block_type = block_type.lower()
    if block_type == "plain":
        return PlainBlock(in_ch, out_ch, norm, activation, dropout)
    if block_type == "residual":
        return ResidualBlock(in_ch, out_ch, norm, activation, dropout)
    raise ValueError(f"unknown block_type {block_type!r}; expected one of {BLOCK_TYPES}")
