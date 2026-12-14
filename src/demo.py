"""Interactive intercom demo: listen with the laptop microphone and decide.

Uses ONE model, ``models/best.pt`` (chosen on validation, see notebook 05), and
its calibration ``models/best.json`` (thresholds chosen on the validation set).

The recording goes through exactly the same preprocessing as the training data
(``src/preprocessing/preprocess.py``): mono 16 kHz -> silence removal -> peak
normalization -> 3 s clips -> log-mel 64 x 188 -> per-clip normalization.

Decision for one recording (several 3 s clips):

* every clip is passed ``passes`` times through the network with dropout ON
  (Monte Carlo dropout, technique #8); p(allowed) = mean over passes and clips
  (averaging several clips makes the decision much more reliable than one clip);
* p(allowed) close to the threshold -> "not sure, please repeat": the distance
  |logit(p) - logit(threshold)| is below ``repeat_margin`` (on validation the
  10 % of clips closest to the threshold);
* otherwise p(allowed) >= ``threshold`` -> ADMIT, else DENY.

Why not the MC-dropout entropy for "repeat": entropy measures the distance from
p = 0.5, but the threshold of this model is ~0.26, so confident allowed
speakers (p ~ 0.9) looked "uncertain" and were asked to repeat most of the time.

Usage (from the repository root)::

    python -m src.demo --calibrate          # writes models/best.json (needs data/spectrograms)
    python -m src.demo --listen 5           # record 5 s from the microphone and decide
    python -m src.demo data/wav/1_Damian_3.wav   # decide for an audio file

or in ``notebooks/06_demo.ipynb``.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import torch

from src.model.dataset import normalize_spec
from src.model.load_demo import load_model_for_demo
from src.model.mc_dropout import enable_mc_dropout
from src.model.utils import SEED, set_seed
from src.preprocessing.preprocess import SR, cut_clips, mel_spectrogram, normalize, remove_silence

MODEL = Path("models/best.pt")
CALIBRATION = Path("models/best.json")
PASSES = 30
REPEAT_FRACTION = 0.10  # share of validation clips closest to the threshold -> "please repeat"
VOICE_DB = -50          # a 64 ms frame louder than this (dBFS, before normalization) counts as voice
MIN_VOICE_SEC = 1.0     # less voice than this -> "NO SPEECH"
# Why an absolute level: silence removal (as in training) is relative to the loudest part of the
# recording, so in a silent recording the room noise was kept, normalized to full scale and the
# network (which never saw pure noise) admitted it. Laptop mic: silence < -55 dBFS, speech -40..-20
# (sounddevice); in the browser (raw signal, Bunker 7) speech is quieter, median frame about -48.


@dataclass
class Decision:
    verdict: str            # "ADMIT", "DENY", "REPEAT" (unsure) or "NO SPEECH"
    p_allowed: float        # mean MC probability of class 1 over the clips
    margin: float           # |logit(p) - logit(threshold)|: 0 = on the threshold, larger = surer
    n_clips: int
    speech_sec: float       # seconds of speech left after silence removal
    clip_p: list            # p(allowed) per 3 s clip

    @property
    def confidence(self) -> float:
        """Confidence of the decision, 0.5 (on the threshold) ... 1: the probability
        re-centred on the decision threshold, sigmoid(|logit(p) - logit(threshold)|)."""
        return float(1 / (1 + np.exp(-self.margin)))

    def __str__(self):
        text = {"ADMIT": "ADMIT - welcome, the door opens",
                "DENY": "DENY - you are not on the list",
                "REPEAT": "NOT SURE - please say something again",
                "NO SPEECH": "NO SPEECH - please speak louder or longer"}[self.verdict]
        if self.verdict == "NO SPEECH":
            return text
        return (f"{text}\n  p(allowed) = {self.p_allowed:.2f}   confidence = {self.confidence:.0%}"
                f"   margin to threshold = {self.margin:.2f}   ({self.n_clips} clip(s), "
                f"{self.speech_sec:.1f} s of speech)")


def voice_seconds(y: np.ndarray) -> float:
    """Seconds of 16 kHz audio whose frame RMS is above ``VOICE_DB`` (absolute level)."""
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    return float(np.sum(20 * np.log10(rms + 1e-10) > VOICE_DB) * 256 / SR)


class Intercom:
    """The best model + its validation-calibrated thresholds."""

    def __init__(self, model_path=MODEL, calibration=CALIBRATION, passes=PASSES):
        self.model = load_model_for_demo(model_path)
        cal = json.loads(Path(calibration).read_text())
        self.threshold = cal["threshold"]
        self.repeat_margin = cal["repeat_margin"]
        self.passes = passes

    # ---------- preprocessing: identical to the training data ----------
    @staticmethod
    def spectrograms(y: np.ndarray, sr: int):
        """Waveform -> (normalized spectrograms (n, 1, 64, 188), seconds of speech)."""
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)  # mono
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        if voice_seconds(y) < MIN_VOICE_SEC:
            return np.zeros((0, 1, 64, 188), np.float32), 0.0
        y = remove_silence(y)
        speech_sec = len(y) / SR
        clips = cut_clips(normalize(y))
        x = [normalize_spec(mel_spectrogram(c), "clip") for c in clips]
        return np.stack(x)[:, None].astype(np.float32) if x else np.zeros((0, 1, 64, 188), np.float32), speech_sec

    # ---------- decision ----------
    @torch.no_grad()
    def decide(self, y: np.ndarray, sr: int) -> Decision:
        x, speech_sec = self.spectrograms(y, sr)
        if len(x) == 0:
            return Decision("NO SPEECH", 0.0, 0.0, 0, speech_sec, [])
        set_seed(SEED)  # the same recording always gives the same answer
        enable_mc_dropout(self.model)
        xt = torch.from_numpy(x)
        runs = np.stack([torch.softmax(self.model(xt), 1)[:, 1].numpy() for _ in range(self.passes)])
        self.model.eval()
        clip_p = runs.mean(0)                   # MC mean per clip
        p = float(clip_p.mean())
        margin = float(abs(logit(p) - logit(self.threshold)))
        if margin < self.repeat_margin:
            verdict = "REPEAT"
        else:
            verdict = "ADMIT" if p >= self.threshold else "DENY"
        return Decision(verdict, p, margin, len(x), speech_sec, [round(float(v), 3) for v in clip_p])

    def decide_file(self, path) -> Decision:
        y, sr = librosa.load(path, sr=None, mono=True)
        return self.decide(y, sr)

    def listen(self, seconds=5.0, sr=SR):
        """Record from the default microphone, return (decision, waveform)."""
        import sounddevice as sd  # only needed for the live demo
        print(f"Listening for {seconds:g} s ... speak now")
        y = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
        sd.wait()
        y = y[:, 0]
        print("done")
        return self.decide(y, sr), y


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate(model_path=MODEL, out=CALIBRATION, passes=PASSES):
    """Choose both thresholds on the VALIDATION set and save them next to the model.

    threshold: EER point of the MC mean on validation (FAR = FRR);
    repeat_margin: the 10 % of validation clips closest to the threshold (in logit
    space) would be asked to repeat."""
    from src.model.mc_dropout import run_mc

    clips, summ, thr = run_mc(model_path, passes=passes)
    val = clips["val"]
    margin = float(np.quantile(np.abs(logit(val["mean"].values) - logit(thr)), REPEAT_FRACTION))
    s = summ.set_index("part")
    cal = {
        "model": str(model_path),
        "threshold": round(float(thr), 4),
        "repeat_margin": round(margin, 4),
        "passes": passes,
        "repeat_fraction_on_val": REPEAT_FRACTION,
        "chosen_on": "validation set (data/splits/val.txt)",
        "val_mc_EER": round(float(s.loc["val", "mc_EER"]), 4),
        "test_mc_EER": round(float(s.loc["test", "mc_EER"]), 4),
    }
    Path(out).write_text(json.dumps(cal, indent=2) + "\n")
    print(json.dumps(cal, indent=2))
    return cal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="audio files to classify")
    ap.add_argument("--listen", type=float, metavar="SEC", help="record SEC seconds from the microphone")
    ap.add_argument("--calibrate", action="store_true", help="write models/best.json from the validation set")
    a = ap.parse_args()
    if a.calibrate:
        calibrate()
        return
    ic = Intercom()
    for f in a.files:
        print(f"{f}:\n{ic.decide_file(f)}\n")
    if a.listen:
        print(ic.listen(a.listen)[0])


if __name__ == "__main__":
    main()
