"""Transfer learning with an ImageNet-pretrained ResNet18 (technique #10).

The spectrogram (1 x 64 x 188) is treated as a grayscale image and repeated to
3 channels, because the pretrained first layer expects RGB. The last layer is
replaced by a new 2-class layer. Three modes:

* ``frozen``    pretrained weights fixed, only the new last layer is trained
                (the network is used as a fixed feature extractor; its BatchNorm
                layers stay in eval mode)
* ``finetune``  pretrained weights as the starting point, all layers trained
                (usually with a smaller learning rate, 1e-4)
* ``scratch``   the same ResNet18, random initialization, all layers trained
                -> shows how much of the difference comes from pretraining and
                how much from the bigger architecture

ImageNet photos and spectrograms look very different, so it is an open question
whether the pretrained filters help; that is what the comparison measures.

Config (configs/transfer/*.yaml)::

    name: resnet18_finetune
    model: resnet18
    mode: finetune          # frozen | finetune | scratch
    input_shape: [1, 64, 188]
    n_classes: 2

The first run downloads the weights (~45 MB) to ~/.cache/torch/hub.
"""
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

MODES = ("frozen", "finetune", "scratch")
TRANSFER_MODELS = ("resnet18",)


class TransferResNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        mode = cfg.get("mode", "finetune")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.cfg, self.mode = dict(cfg), mode
        weights = None if mode == "scratch" else ResNet18_Weights.IMAGENET1K_V1
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, int(cfg.get("n_classes", 2)))
        if mode == "frozen":
            for name, p in self.net.named_parameters():
                p.requires_grad = name.startswith("fc.")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.mode == "frozen":  # keep the pretrained BatchNorm statistics fixed
            for m in self.net.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        return self.net(x.expand(-1, 3, -1, -1))  # grayscale -> 3 channels


def is_transfer_config(cfg: dict) -> bool:
    return cfg.get("model") in TRANSFER_MODELS


def build_transfer_model(cfg: dict) -> TransferResNet:
    return TransferResNet(cfg)
