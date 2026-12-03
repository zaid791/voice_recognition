"""Preprocessing: data/wav -> clips -> spectrograms (see data_format_spec.md).

Prerequisite: src/tools/SoundFileConverter.py converted data/raw to data/wav
and src/tools/CSVMaker.py wrote data/metadata.csv.

Stages (the originals in raw/ and wav/ are never modified):
    data/wav/          WAV from SoundFileConverter (sample rate / channels may vary)
 -> data/clips/        mono, 16 kHz, silence removed (optional), peak-normalized,
                       cut into clips of CLIP_SEC seconds:  {recording}_c005.wav
 -> data/spectrograms/ log-mel spectrograms as .npy:         {recording}_c005.npy
                       + index.csv  (file|class|speaker_id|recording|clip_idx)

A *recording* is one wav file, e.g. ``0_1088_3`` (class 0, speaker 1088, take 3).
The speaker is taken from data/metadata.csv, so ``speaker_id`` in index.csv is the
real speaker and ``recording`` identifies the source file of every clip.

Experiment #2 (excerpt length) and #1 (silence removed vs. kept) need several
versions of the data. The default version (3 s, silence removed) lives in
data/clips and data/spectrograms; every other version gets its own folders, e.g.
data/clips_2s, data/spectrograms_2s, data/spectrograms_5s_keepsil
(see ``variant_dirs``).

Run from the repository root:
    python -m src.preprocessing.preprocess all                       # default 3 s
    python -m src.preprocessing.preprocess all --clip-sec 2          # -> *_2s
    python -m src.preprocessing.preprocess all --keep-silence        # -> *_3s_keepsil
    python -m src.preprocessing.preprocess variants                  # 1/2/3/5 s, silence on/off
"""
import argparse
import csv
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 16000
CLIP_SEC = 3.0
N_FFT = 1024
HOP = 256
N_MELS = 64
TOP_DB = 30  # silence: more than 30 dB below the peak
MIN_FRAC = 0.5  # a remainder shorter than half a clip is dropped, longer ones are padded
CLIP_LENGTHS = (1.0, 2.0, 3.0, 5.0)  # experiment #2


def variant_name(clip_sec=CLIP_SEC, silence=True) -> str:
    """Suffix of the data folders for one preprocessing variant ('' for the default)."""
    if clip_sec == CLIP_SEC and silence:
        return ""
    name = f"_{clip_sec:g}s"
    return name if silence else name + "_keepsil"


def variant_dirs(data="data", clip_sec=CLIP_SEC, silence=True):
    """(clips_dir, spec_dir) of one variant, e.g. data/clips_2s, data/spectrograms_2s."""
    d, v = Path(data), variant_name(clip_sec, silence)
    return d / f"clips{v}", d / f"spectrograms{v}"


def read_metadata(path="data/metadata.csv") -> dict:
    """recording id (wav stem) -> (class, speaker_id) from data/metadata.csv."""
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="|"):
            out[Path(row["file"]).stem] = (row["class"], row["speaker_id"])
    return out


def parse_recording(stem: str):
    """Fallback if a wav is missing in metadata.csv: '{class}_{speaker}_{n}'."""
    cls, speaker, _ = stem.split("_", 2)
    return cls, speaker


def remove_silence(y, top_db=TOP_DB):
    """Drop all passages that are more than ``top_db`` dB below the peak."""
    intervals = librosa.effects.split(y, top_db=top_db)
    if len(intervals) == 0:
        return y
    return np.concatenate([y[s:e] for s, e in intervals])


def normalize(y, peak=0.95):
    """Peak normalization of the waveform (loudness differences between devices)."""
    m = np.max(np.abs(y))
    return y if m < 1e-8 else y / m * peak


def cut_clips(y, clip_sec=CLIP_SEC, min_frac=MIN_FRAC):
    """Cut a waveform into clips of ``clip_sec`` seconds (last one padded or dropped)."""
    n_len = int(SR * clip_sec)
    clips = []
    for start in range(0, len(y), n_len):
        c = y[start:start + n_len]
        if len(c) < n_len * min_frac:
            continue
        if len(c) < n_len:
            c = np.pad(c, (0, n_len - len(c)))
        clips.append(c)
    return clips


# ---------- stage 1: wav -> clips ----------
def make_clips(wav_dir, clips_dir, clip_sec=CLIP_SEC, silence=True, min_frac=MIN_FRAC):
    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old in clips_dir.glob("*.wav"):  # no stale clips from an earlier run
        old.unlink()
    n_files = n_clips = n_empty = 0
    for p in sorted(Path(wav_dir).glob("*.wav")):
        try:
            y, _ = librosa.load(p, sr=SR, mono=True)  # mono + resample to 16 kHz
        except Exception as e:
            print(f"[WARN] {p.name}: {e}")
            continue
        if silence:
            y = remove_silence(y)
        clips = cut_clips(normalize(y), clip_sec, min_frac)
        for idx, c in enumerate(clips):
            sf.write(clips_dir / f"{p.stem}_c{idx:03d}.wav", c, SR, subtype="PCM_16")
        n_files += 1
        n_clips += len(clips)
        n_empty += not clips
    print(f"clips: {n_clips} clips ({clip_sec:g}s) from {n_files} files "
          f"({n_empty} too short) -> {clips_dir}")


# ---------- stage 2: clips -> spectrograms ----------
def mel_spectrogram(y):
    """Log-mel spectrogram in dB, shape (N_MELS, frames)."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def make_spectrograms(clips_dir, spec_dir, metadata="data/metadata.csv"):
    spec_dir = Path(spec_dir)
    spec_dir.mkdir(parents=True, exist_ok=True)
    for old in spec_dir.glob("*.npy"):
        old.unlink()
    meta = read_metadata(metadata) if Path(metadata).exists() else {}
    rows = []
    for p in sorted(Path(clips_dir).glob("*.wav")):
        recording, sep, idx = p.stem.rpartition("_c")
        if not sep or not idx.isdigit():
            print(f"[WARN] name does not match {{recording}}_c000: {p.name}")
            continue
        cls, speaker = meta.get(recording) or parse_recording(recording)
        y, _ = sf.read(p, dtype="float32")
        np.save(spec_dir / f"{p.stem}.npy", mel_spectrogram(y))
        rows.append([f"{p.stem}.npy", cls, speaker, recording, int(idx)])
    with open(spec_dir / "index.csv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="|")  # same format as data/metadata.csv
        w.writerow(["file", "class", "speaker_id", "recording", "clip_idx"])
        w.writerows(rows)
    print(f"spectrograms: {len(rows)} .npy -> {spec_dir} (+ index.csv)")


def run(data="data", clip_sec=CLIP_SEC, silence=True, stage="all"):
    """Build one preprocessing variant."""
    d = Path(data)
    clips_dir, spec_dir = variant_dirs(d, clip_sec, silence)
    if stage in ("clips", "all"):
        make_clips(d / "wav", clips_dir, clip_sec, silence=silence)
    if stage in ("spectrograms", "all"):
        make_spectrograms(clips_dir, spec_dir, d / "metadata.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["clips", "spectrograms", "all", "variants"])
    ap.add_argument("--data", default="data", help="base folder (default: data)")
    ap.add_argument("--clip-sec", type=float, default=CLIP_SEC)
    ap.add_argument("--keep-silence", action="store_true", help="do not remove silence")
    a = ap.parse_args()
    if a.stage == "variants":
        for sec in CLIP_LENGTHS:
            for silence in (True, False):
                run(a.data, sec, silence)
    else:
        run(a.data, a.clip_sec, not a.keep_silence, a.stage)


if __name__ == "__main__":
    main()
