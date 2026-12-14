"""Audio bytes -> decision of the intercom (src/demo.py) for the live demo."""
from __future__ import annotations

import io
import os
import time
import logging
import tempfile
from pathlib import Path

import av
import librosa
import numpy as np
import soundfile as sf
import torch

from src.demo import CALIBRATION, Intercom, voice_seconds
from src.preprocessing.preprocess import SR

log = logging.getLogger("uvicorn.error")  # printed in the uvicorn terminal

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_ROOT / "models" / "best.pt"


def _sniff_suffix(data: bytes, filename: str) -> str:
    """Pick a file extension from magic bytes (browser uploads are often webm/mp4)."""
    suffix = Path(filename).suffix.lower()
    if data[:4] == b"RIFF":
        return ".wav"
    if data[:4] == b"OggS":
        return ".ogg"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:4] == b"\x1aE\xdf\xa3":  # EBML → webm/mkv
        return ".webm"
    if len(data) > 12 and data[4:8] == b"ftyp":
        return ".mp4"
    if suffix in {".wav", ".flac", ".ogg", ".webm", ".mp4", ".m4a", ".mp3"}:
        return suffix
    return ".webm"


def _load_with_av(path: str) -> np.ndarray:
    """Decode any ffmpeg-supported file to mono float32 @ 16 kHz via PyAV."""
    container = av.open(path)
    stream = container.streams.audio[0]
    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=SR)
    chunks: list[np.ndarray] = []
    for frame in container.decode(stream):
        for out in resampler.resample(frame):
            arr = out.to_ndarray()
            chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
    for out in resampler.resample(None):
        arr = out.to_ndarray()
        chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
    container.close()
    if not chunks:
        raise ValueError("no audio frames decoded")
    return np.concatenate(chunks).astype(np.float32)


def load_audio_bytes(data: bytes, filename: str = "audio.webm") -> np.ndarray:
    """Decode uploaded mic audio (wav/webm/ogg/mp4) to mono float32 at 16 kHz.

    Browser ``MediaRecorder`` usually sends **webm/opus**, which SoundFile cannot
    read from a BytesIO — write a temp file and decode with PyAV (FFmpeg).
    """
    if not data:
        raise ValueError("empty audio")
    suffix = _sniff_suffix(data, filename)

    if suffix == ".wav":
        try:
            y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
            if getattr(y, "ndim", 1) > 1:
                y = y.mean(axis=1)
            if sr != SR:
                y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=SR)
            return np.asarray(y, dtype=np.float32)
        except Exception:
            pass

    # webm/mp4/ogg/m4a: need a real path for demuxers
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            return _load_with_av(tmp.name)
        except Exception:
            y, _ = librosa.load(tmp.name, sr=SR, mono=True)
            return y.astype(np.float32)


class DemoModel:
    """The intercom of ``src/demo.py`` (same model, thresholds and decision as notebook 06),
    loaded once for the API lifespan.

    Decision for one capture: every 3 s clip x 30 MC-dropout passes -> mean p(allowed),
    compared with the validation-EER threshold of ``models/best.json``; scores close to the
    threshold -> REPEAT, (almost) no voice -> NO SPEECH.
    """

    def __init__(self, checkpoint: Path | None = None, device: str = "cpu"):
        self.checkpoint = Path(checkpoint or DEFAULT_CHECKPOINT)
        self.device = torch.device(device)
        if not self.checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint}. "
                f"Expected models/best.pt (in git) or set BUNKER_CHECKPOINT."
            )
        # thresholds in models/best.json were chosen on validation for models/best.pt
        self.intercom = Intercom(model_path=self.checkpoint, calibration=CALIBRATION)
        self.model_name = self.checkpoint.stem
        self.threshold = self.intercom.threshold

    def predict_bytes(self, data: bytes, filename: str = "audio.webm") -> dict:
        y = load_audio_bytes(data, filename)
        save_dir = os.environ.get("BUNKER_SAVE_DIR")  # debugging: keep the decoded takes
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            sf.write(Path(save_dir) / f"take_{time.strftime('%H%M%S')}.wav", y, SR)
        d = self.intercom.decide(y, SR)
        log.info("predict: %.1f s audio, %.1f s voice (> -45 dBFS), %.1f s after silence removal, "
                 "%d clip(s), p(allowed)=%.2f -> %s", len(y) / SR, voice_seconds(y), d.speech_sec,
                 d.n_clips, d.p_allowed, d.verdict)
        cls = {"ADMIT": 1, "DENY": 0}.get(d.verdict)  # None for REPEAT / NO SPEECH
        label = {"ADMIT": "saviour", "DENY": "intruder",
                 "REPEAT": "repeat", "NO SPEECH": "no_speech"}[d.verdict]
        return {
            "class": cls,
            "label": label,
            "verdict": d.verdict,
            "confidence": d.confidence if d.verdict != "NO SPEECH" else 0.0,
            "p_allowed": d.p_allowed,
            "threshold": self.threshold,
            "clips": d.n_clips,
        }
