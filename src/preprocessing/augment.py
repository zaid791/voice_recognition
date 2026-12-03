"""Data augmentation for experiment #1 (applied to the TRAINING set only).

Four techniques, each can be switched on separately:

=========  ===========  =======================================================
name       works on     what it does
=========  ===========  =======================================================
noise      waveform     adds white noise at a random SNR (default 10-30 dB)
shift      waveform     circular time shift by up to +-50 % of the clip
specaug    spectrogram  SpecAugment: masks random mel bands and time frames
mixup      batch        mixes two clips and their labels (in the training loop)
=========  ===========  =======================================================

Waveform augmentations need the clip as audio, so the dataset then loads the
wav from data/clips* and computes the mel spectrogram on the fly (a few ms per
clip). Without them the precomputed .npy files are used.

Usage::

    aug = Augmenter.from_string("noise,shift,specaug")   # or "none"
    y = aug.waveform(y)            # before the mel spectrogram
    x = aug.spectrogram(x)         # after normalization
    # mixup: see mixup_batch / mixup_loss, used in src/model/train.py

All randomness comes from numpy / torch, which src.model.utils.set_seed fixes.
Robustness *tests* with noise and reverb (P4) are separate: src/tools/NoiseAdder.py.
"""
from dataclasses import dataclass

import numpy as np
import torch

NAMES = ("noise", "shift", "specaug", "mixup")


@dataclass
class Augmenter:
    noise: bool = False
    shift: bool = False
    specaug: bool = False
    mixup: bool = False
    p: float = 0.5                  # probability per clip for noise / shift / specaug
    snr_db: tuple = (10.0, 30.0)    # noise: random SNR range in dB
    max_shift: float = 0.5          # shift: max fraction of the clip length
    freq_masks: int = 2             # specaug: number of masks
    freq_width: int = 8             #   max width in mel bands (of 64)
    time_masks: int = 2
    time_width: int = 20            #   max width in frames (20 frames = 0.32 s)
    mixup_alpha: float = 0.4        # mixup: Beta(alpha, alpha)

    @classmethod
    def from_string(cls, spec: str = "none", **kw) -> "Augmenter":
        """'none' or a comma separated list of NAMES, e.g. 'noise,specaug'."""
        on = {s.strip() for s in (spec or "none").split(",") if s.strip() and s.strip() != "none"}
        unknown = on - set(NAMES)
        if unknown:
            raise ValueError(f"unknown augmentation(s) {sorted(unknown)}, choose from {NAMES}")
        return cls(**{n: n in on for n in NAMES}, **kw)

    def __str__(self):
        on = [n for n in NAMES if getattr(self, n)]
        return ",".join(on) if on else "none"

    @property
    def needs_waveform(self) -> bool:
        return self.noise or self.shift

    # ---------- waveform ----------
    def waveform(self, y: np.ndarray) -> np.ndarray:
        if self.shift and np.random.rand() < self.p:
            y = time_shift(y, self.max_shift)
        if self.noise and np.random.rand() < self.p:
            y = add_noise(y, np.random.uniform(*self.snr_db))
        return y

    # ---------- spectrogram ----------
    def spectrogram(self, x: np.ndarray) -> np.ndarray:
        if self.specaug and np.random.rand() < self.p:
            x = spec_augment(x, self.freq_masks, self.freq_width, self.time_masks, self.time_width)
        return x


def add_noise(y: np.ndarray, snr_db: float) -> np.ndarray:
    """White Gaussian noise with a given signal-to-noise ratio (dB)."""
    p_signal = np.mean(y ** 2)
    if p_signal < 1e-12:
        return y
    p_noise = p_signal / (10 ** (snr_db / 10))
    return (y + np.random.normal(0, np.sqrt(p_noise), len(y))).astype(np.float32)


def time_shift(y: np.ndarray, max_frac: float = 0.5) -> np.ndarray:
    """Circular shift by a random amount of up to ``max_frac`` of the length.
    The word order changes but the voice does not - the label stays valid."""
    n = int(len(y) * max_frac)
    return np.roll(y, np.random.randint(-n, n + 1)) if n else y


def spec_augment(x: np.ndarray, freq_masks=2, freq_width=8, time_masks=2, time_width=20,
                 fill=None) -> np.ndarray:
    """SpecAugment (Park et al. 2019) without time warping.
    ``x`` is (n_mels, frames); masked areas are set to ``fill`` (default: mean)."""
    x = x.copy()
    fill = x.mean() if fill is None else fill
    n_mels, n_frames = x.shape
    for _ in range(freq_masks):
        w = np.random.randint(0, freq_width + 1)
        f0 = np.random.randint(0, max(1, n_mels - w))
        x[f0:f0 + w, :] = fill
    for _ in range(time_masks):
        w = np.random.randint(0, min(time_width, n_frames // 4) + 1)
        t0 = np.random.randint(0, max(1, n_frames - w))
        x[:, t0:t0 + w] = fill
    return x


def mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    """mixup (Zhang et al. 2018): x' = lam*x_i + (1-lam)*x_j.
    Returns (x', y_a, y_b, lam); use with ``mixup_loss``."""
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[perm], y, y[perm], lam


def mixup_loss(criterion, logits, y_a, y_b, lam):
    """Loss for a mixed batch: lam * loss(y_a) + (1-lam) * loss(y_b)."""
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
