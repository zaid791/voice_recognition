"""Audio bytes → mel spectrogram → class prediction for the live demo."""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import av
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from src.model.dataset import normalize_spec
from src.model.load_demo import load_model_for_demo
from src.preprocessing.preprocess import (
    CLIP_SEC,
    SR,
    cut_clips,
    mel_spectrogram,
    normalize,
    remove_silence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_ROOT / "models" / "depth_4.pt"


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


def waveform_to_spec(
    y: np.ndarray,
    *,
    clip_sec: float = CLIP_SEC,
    silence: bool = True,
    norm: str = "clip",
) -> np.ndarray:
    """Match training preprocess: silence trim, peak norm, one clip, log-mel, clip-norm."""
    if silence:
        y = remove_silence(y)
    y = normalize(y)
    clips = cut_clips(y, clip_sec=clip_sec)
    if not clips:
        # too short after silence removal — pad/truncate raw normalized audio
        n = int(SR * clip_sec)
        if len(y) < n:
            y = np.pad(y, (0, n - len(y)))
        else:
            y = y[:n]
        clip = y
    else:
        clip = clips[0]
    spec = mel_spectrogram(clip)  # (n_mels, frames)
    spec = normalize_spec(spec, norm=norm)
    return spec.astype(np.float32)


class DemoModel:
    """Holds the loaded network for the API lifespan."""

    def __init__(self, checkpoint: Path | None = None, device: str = "cpu"):
        self.checkpoint = Path(checkpoint or DEFAULT_CHECKPOINT)
        self.device = torch.device(device)
        if not self.checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint}. "
                f"Train first, e.g. python -m src.model.train "
                f"--config configs/architecture/depth_4.yaml --epochs 30 --name depth_4"
            )
        self.model = load_model_for_demo(self.checkpoint, device=str(self.device))
        self.model_name = self.checkpoint.stem

    @torch.no_grad()
    def predict_bytes(self, data: bytes, filename: str = "audio.webm") -> dict:
        y = load_audio_bytes(data, filename)
        spec = waveform_to_spec(y)
        x = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1,H,W)
        # Resize time dim if hop produces slightly different width than training
        target_t = None
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        if "input_shape" in ckpt:
            target_t = int(ckpt["input_shape"][-1])
        if target_t and x.shape[-1] != target_t:
            x = F.interpolate(x, size=(x.shape[-2], target_t), mode="bilinear", align_corners=False)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred = int(probs.argmax().item())
        conf = float(probs[pred].item())
        label = "saviour" if pred == 1 else "intruder"
        return {"class": pred, "label": label, "confidence": conf}
