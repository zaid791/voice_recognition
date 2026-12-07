"""Test scenarios: influence of noise and reverberation on one trained network.

Every scenario takes the clean TEST clips (wav, data/clips*), corrupts the
waveform, computes the log-mel spectrogram again and classifies it with the
decision threshold chosen on the CLEAN validation set (EER threshold). The model
is never trained on these corruptions, so this measures how the intercom behaves
in a noisier / more echoic place than the recordings it learned from.

The corruptions are deliberately crude (as allowed by the project description):

==============  ===================================================================
scenario        what is done to the clip
==============  ===================================================================
clean           nothing (reference)
white_<snr>     white Gaussian noise at SNR 20 / 10 / 5 / 0 dB
pink_<snr>      pink (1/f) noise, more energy at low frequencies like street /
                ventilation noise, at SNR 10 / 0 dB
babble_<snr>    3 clips of other speakers (class 0, training set) mixed in,
                like people talking in the corridor, at SNR 10 / 5 dB
echo            one echo after 100 ms with 0.3 amplitude (src/tools/NoiseAdder.py)
reverb_<rt60>   synthetic room impulse response: exponentially decaying noise
                with reverberation time RT60 = 0.3 / 0.6 / 1.0 s
reverb+noise    reverb 0.6 s followed by white noise 10 dB
==============  ===================================================================

After the corruption the clip is peak-normalized again (as in preprocessing).
Every scenario uses its own fixed random seed, so the results are reproducible.

    python -m src.model.robustness models/p4_adam.pt [more checkpoints]

Output: results/p4_robustness.csv, one row per (model, scenario).
"""
import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import fftconvolve

from src.model.dataset import clips_dir_for, normalize_spec
from src.model.evaluate import eval_datasets, load_checkpoint, predict_scores
from src.model.metrics import compute_eer, metrics_at_threshold
from src.model.utils import SEED
from src.preprocessing.augment import add_noise
from src.preprocessing.preprocess import SR, mel_spectrogram, normalize
from src.tools.NoiseAdder import add_simple_reverb

RESULTS = Path("results/p4_robustness.csv")


# ---------- corruptions (waveform -> waveform) ----------
def scale_to_snr(y: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add ``noise`` to ``y`` so that the signal-to-noise ratio is ``snr_db``."""
    p_y, p_n = np.mean(y ** 2), np.mean(noise ** 2)
    if p_y < 1e-12 or p_n < 1e-12:
        return y
    return y + noise * np.sqrt(p_y / (p_n * 10 ** (snr_db / 10)))


def pink_noise(n: int, rng) -> np.ndarray:
    """1/f noise: white noise shaped in the frequency domain."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec))
    spec[1:] /= np.sqrt(f[1:])
    return np.fft.irfft(spec, n)


def room_impulse_response(rt60: float, rng, sr=SR) -> np.ndarray:
    """Crude RIR: direct sound + exponentially decaying noise (-60 dB after rt60 s)."""
    t = np.arange(int(sr * rt60)) / sr
    rir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)  # ln(1000) = 6.9
    rir[0] = 1.0
    return rir / np.abs(rir).sum() * 4


def reverb(y: np.ndarray, rt60: float, rng) -> np.ndarray:
    return fftconvolve(y, room_impulse_response(rt60, rng))[: len(y)]


def make_scenarios(babble_pool: list) -> dict:
    """name -> function(y, rng) -> corrupted y."""
    def babble(y, rng, snr):
        idx = rng.choice(len(babble_pool), 3, replace=False)
        noise = sum(babble_pool[i][: len(y)] for i in idx)
        return scale_to_snr(y, noise, snr)

    sc = {"clean": lambda y, rng: y}
    for snr in (20, 10, 5, 0):
        sc[f"white_{snr}dB"] = lambda y, rng, s=snr: add_noise(y, s)  # uses np.random (seeded)
    for snr in (10, 0):
        sc[f"pink_{snr}dB"] = lambda y, rng, s=snr: scale_to_snr(y, pink_noise(len(y), rng), s)
    for snr in (10, 5):
        sc[f"babble_{snr}dB"] = lambda y, rng, s=snr: babble(y, rng, s)
    sc["echo"] = lambda y, rng: add_simple_reverb(y, delay_samples=int(0.1 * SR), decay=0.3)
    for rt in (0.3, 0.6, 1.0):
        sc[f"reverb_{rt}s"] = lambda y, rng, r=rt: reverb(y, r, rng)
    sc["reverb_0.6s+white_10dB"] = lambda y, rng: add_noise(reverb(y, 0.6, rng), 10)
    return sc


# ---------- evaluation ----------
def _load_wavs(ds) -> list:
    clips_dir = clips_dir_for(ds.spec_dir)
    return [sf.read(clips_dir / f.with_suffix(".wav").name, dtype="float32")[0] for f in ds.files]


def _babble_pool(train_ds, n=200, seed=SEED) -> list:
    """Clean class-0 training clips used as background speakers."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(train_ds.labels == 0)
    files = [train_ds.files[i] for i in rng.choice(idx, min(n, len(idx)), replace=False)]
    clips_dir = clips_dir_for(train_ds.spec_dir)
    return [sf.read(clips_dir / f.with_suffix(".wav").name, dtype="float32")[0] for f in files]


@torch.no_grad()
def _scores(model, wavs, norm, stats, device="cpu", batch=64):
    xs = [normalize_spec(mel_spectrogram(normalize(y.astype(np.float32))), norm, stats) for y in wavs]
    out = []
    for i in range(0, len(xs), batch):
        x = torch.from_numpy(np.stack(xs[i:i + batch]).astype(np.float32)).unsqueeze(1).to(device)
        out.append(torch.softmax(model(x), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def evaluate_scenarios(checkpoint, device="cpu", scenarios=None) -> pd.DataFrame:
    """One row per scenario: FAR / FRR / macro F1 at the clean-val EER threshold, EER."""
    model, ckpt = load_checkpoint(checkpoint, device)
    model.eval()
    ds = eval_datasets(ckpt)
    norm, stats = ckpt.get("config", {}).get("norm", "clip"), ckpt.get("norm_stats")
    _, thr = compute_eer(*predict_scores(model, torch.utils.data.DataLoader(ds["val"], batch_size=64), device))
    test_wavs, labels = _load_wavs(ds["test"]), ds["test"].labels
    all_sc = make_scenarios(_babble_pool(ds["train"]))
    rows = []
    for name, fn in all_sc.items():
        if scenarios and name not in scenarios:
            continue
        seed = SEED + zlib.crc32(name.encode()) % 10_000  # fixed seed per scenario
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        corrupted = [fn(y, rng).astype(np.float32) for y in test_wavs]
        m = metrics_at_threshold(labels, _scores(model, corrupted, norm, stats, device), thr)
        rows.append({"model": Path(checkpoint).stem, "scenario": name, "threshold": thr,
                     **{k: m[k] for k in ("macro_f1", "FAR", "FRR", "EER", "AUC", "accuracy")}})
        print(f"{name:24s} F1 {m['macro_f1']:.3f}  FAR {m['FAR']:.3f}  FRR {m['FRR']:.3f}  EER {m['EER']:.3f}")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    new = pd.concat([evaluate_scenarios(c, a.device) for c in a.checkpoints], ignore_index=True)
    if RESULTS.exists():
        prev = pd.read_csv(RESULTS)
        new = pd.concat([prev[~prev["model"].isin(new["model"])], new], ignore_index=True)
    RESULTS.parent.mkdir(exist_ok=True)
    new.to_csv(RESULTS, index=False)
    print(f"saved -> {RESULTS}")


if __name__ == "__main__":
    main()
