"""Dataset for the mel spectrograms produced by src/preprocessing/preprocess.py.

Input:  data/spectrograms*/*.npy        (n_mels x frames, log-mel in dB)
        data/spectrograms*/index.csv    file|class|speaker_id|recording|clip_idx

Every clip belongs to a *recording* (the wav file it was cut from, e.g. clips
``0_1088_3_c000.npy`` and ``0_1088_3_c001.npy`` both come from ``0_1088_3``).
Splits are always made on recordings / speakers, never on single clips, so clips
of one recording cannot end up in both train and test (data leakage).

Input normalization (experiment #2), option ``norm``:

* ``"clip"``        every spectrogram standardized on its own (zero mean, unit std).
                    Removes loudness differences between recordings.
* ``"global"``      one mean / std computed on the TRAINING set and used for all
                    parts. Keeps relative loudness / spectral level between clips.
* ``"global_band"`` like global, but one mean / std per mel band (per frequency).
* ``"none"``        raw dB values.

Statistics for the global variants come from ``compute_norm_stats`` on the
training part only, so no information from val / test leaks into training.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

SPEC_DIR = Path("data/spectrograms")
NORMS = ("clip", "global", "global_band", "none")


def load_index(spec_dir=SPEC_DIR) -> pd.DataFrame:
    """Read index.csv; make sure there is a ``recording`` column."""
    df = pd.read_csv(Path(spec_dir) / "index.csv", sep="|",
                     dtype={"speaker_id": str, "recording": str})
    if "recording" not in df:  # index.csv from the old preprocessing
        df["recording"] = df["class"].astype(str) + "_" + df["speaker_id"]
    return df


def clips_dir_for(spec_dir) -> Path:
    """data/spectrograms_2s -> data/clips_2s (wav clips of the same variant)."""
    spec_dir = Path(spec_dir)
    return spec_dir.parent / spec_dir.name.replace("spectrograms", "clips", 1)


def compute_norm_stats(index: pd.DataFrame, spec_dir=SPEC_DIR) -> dict:
    """Mean / std over all given spectrograms (pass the TRAINING index only).
    Returns scalars ('mean', 'std') and per-band arrays ('band_mean', 'band_std')."""
    x = np.stack([np.load(Path(spec_dir) / f) for f in index["file"]])  # (N, mels, frames)
    return {"mean": float(x.mean()), "std": float(x.std()),
            "band_mean": x.mean(axis=(0, 2)).astype(np.float32)[:, None],
            "band_std": x.std(axis=(0, 2)).astype(np.float32)[:, None]}


def normalize_spec(x: np.ndarray, norm: str = "clip", stats: dict = None) -> np.ndarray:
    if norm == "clip":
        return (x - x.mean()) / (x.std() + 1e-6)
    if norm == "global":
        return (x - stats["mean"]) / (stats["std"] + 1e-6)
    if norm == "global_band":
        return (x - stats["band_mean"]) / (stats["band_std"] + 1e-6)
    if norm == "none":
        return x
    raise ValueError(f"norm must be one of {NORMS}")


class SpectrogramDataset(Dataset):
    """Returns ``(x, y)`` with x of shape (1, n_mels, frames) and y in {0, 1}.

    norm     see module docstring; "global*" need ``stats`` from the training set
    augment  optional src.preprocessing.augment.Augmenter (training set only)
    """

    def __init__(self, index: pd.DataFrame, spec_dir=SPEC_DIR, norm="clip", stats=None,
                 augment=None):
        if norm.startswith("global") and stats is None:
            raise ValueError(f"norm='{norm}' needs stats=compute_norm_stats(train_index)")
        self.spec_dir = Path(spec_dir)
        self.index = index.reset_index(drop=True)
        self.files = [self.spec_dir / f for f in self.index["file"]]
        self.labels = self.index["class"].astype(int).to_numpy()
        self.norm, self.stats, self.augment = norm, stats, augment
        self.clips_dir = clips_dir_for(self.spec_dir)

    def __len__(self):
        return len(self.files)

    def _load(self, i):
        if self.augment is not None and self.augment.needs_waveform:
            from src.preprocessing.preprocess import mel_spectrogram
            y, _ = sf.read(self.clips_dir / self.files[i].with_suffix(".wav").name, dtype="float32")
            return mel_spectrogram(self.augment.waveform(y))
        return np.load(self.files[i]).astype(np.float32)

    def __getitem__(self, i):
        x = normalize_spec(self._load(i), self.norm, self.stats).astype(np.float32)
        if self.augment is not None:
            x = self.augment.spectrogram(x)
        return torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0), int(self.labels[i])
