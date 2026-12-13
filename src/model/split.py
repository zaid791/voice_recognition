"""Speaker/session split into train / validation / test.

Why not a plain random split?
    Clips of one recording are almost identical (same voice, microphone, room).
    If they end up in train *and* test, the test score is far too optimistic.

The two classes are split differently, because they play different roles at the door:

* class 0 (not allowed) - split **by speaker**.
  A stranger at the door is someone the model has never heard. So every
  class-0 speaker is in exactly one part, and the test set only contains
  unknown voices. This measures FAR on new impostors.

* class 1 (allowed) - split **by session (= recording)** within every speaker.
  The allowed people are known in advance and must be part of the training
  data, otherwise the task is impossible. So every class-1 speaker appears in
  train, val and test, but with *different recordings*. This measures FRR on
  new recordings of known people. (We have no separate session column, so one
  recording file = one session.)
  Exception: the longest class-1 recording of each speaker, if it is longer
  than LONG_SESSION_SEC, always goes to train. One long take can hold most of a
  person's audio; in val/test it would leave the model with little of that
  voice to learn from. Only the longest one is pinned: if a speaker has several
  long takes, the others are split normally, otherwise val/test of that speaker
  would be left with a few seconds. Cutting a take into pieces instead would put
  the same session in train and test (leakage).

The split is made on data/metadata.csv (all recordings), not on the clips, so it
is the same for every preprocessing variant (clip length, silence removal).
Recordings that produce no clip in a variant simply do not appear there.

Stored as three text files, one recording id (wav stem) per line:
    data/splits/train.txt, data/splits/val.txt, data/splits/test.txt
The files are committed to git, so the whole team trains on the same split.

    python -m src.model.split            # print the split (create it if missing)
    python -m src.model.split --force    # create it again
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.model.utils import SEED

SPLIT_DIR = Path("data/splits")
METADATA = Path("data/metadata.csv")
PARTS = ("train", "val", "test")
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
LONG_SESSION_SEC = 120  # longest class-1 recording per speaker, if longer than this, goes to train


def load_recordings(metadata=METADATA) -> pd.DataFrame:
    """One row per recording: recording | class | speaker_id."""
    df = pd.read_csv(metadata, sep="|", dtype={"speaker_id": str, "audio_number": str})
    df["recording"] = df["file"].map(lambda f: Path(f).stem)
    df["class"] = df["class"].astype(int)
    return df[["recording", "class", "speaker_id"]]


def long_recordings(metadata=METADATA, min_sec=LONG_SESSION_SEC) -> set:
    """Ids of the longest class-1 recording of each speaker, if it is longer than
    ``min_sec`` (duration read from the wav). At most one recording per speaker."""
    df = pd.read_csv(metadata, sep="|", dtype={"speaker_id": str})
    df = df[df["class"].astype(int) == 1].copy()
    df["sec"] = [sf.info(f).duration for f in df["file"]]
    longest = df.loc[df.groupby("speaker_id")["sec"].idxmax()]
    return {Path(f).stem for f in longest.loc[longest["sec"] > min_sec, "file"]}


def _split_speakers(rec: pd.DataFrame, rng) -> dict:
    """Class 0: whole speakers go to one part. Greedy fill so that the number of
    *recordings* (not speakers) per part is close to 70/15/15."""
    sizes = rec.groupby("speaker_id").size()
    speakers = list(sizes.index)
    rng.shuffle(speakers)
    # big speakers first (stable for equal sizes, so the shuffle decides ties)
    speakers.sort(key=lambda s: -sizes[s])
    total = sizes.sum()
    count = {p: 0 for p in PARTS}
    out = {p: [] for p in PARTS}
    for s in speakers:
        # part that is furthest below its target
        p = max(PARTS, key=lambda q: FRACTIONS[q] * total - count[q])
        out[p] += rec.loc[rec["speaker_id"] == s, "recording"].tolist()
        count[p] += sizes[s]
    return out


def _split_sessions(rec: pd.DataFrame, rng, pinned=frozenset()) -> dict:
    """Class 1: recordings of every speaker are divided 70/15/15
    (at least one in val and test if the speaker has >= 3 recordings).
    Recordings in ``pinned`` (longest long session per speaker) go straight to train."""
    out = {p: [] for p in PARTS}
    for _, g in rec.groupby("speaker_id"):
        out["train"] += sorted(r for r in g["recording"] if r in pinned)
        ids = sorted(r for r in g["recording"] if r not in pinned)
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * FRACTIONS["test"])) if n >= 3 else 0
        n_val = max(1, round(n * FRACTIONS["val"])) if n >= 3 else 0
        out["test"] += ids[:n_test]
        out["val"] += ids[n_test:n_test + n_val]
        out["train"] += ids[n_test + n_val:]
    return out


def make_split(recordings: pd.DataFrame, seed=SEED, pinned=frozenset()) -> dict:
    """Speaker split for class 0, session split for class 1
    (``pinned`` class-1 recordings always in train)."""
    rng = np.random.default_rng(seed)
    a = _split_speakers(recordings[recordings["class"] == 0], rng)
    b = _split_sessions(recordings[recordings["class"] == 1], rng, pinned)
    return {p: sorted(a[p] + b[p]) for p in PARTS}


def check_split(split: dict, recordings: pd.DataFrame) -> None:
    """Assert the rules above: no recording twice, no class-0 speaker in two parts,
    every class-1 speaker with enough recordings in every part."""
    part_of = {r: p for p in PARTS for r in split[p]}
    assert sum(len(v) for v in split.values()) == len(part_of), "recording in two parts"
    rec = recordings[recordings["recording"].isin(part_of)].assign(
        part=lambda d: d["recording"].map(part_of))
    parts0 = rec[rec["class"] == 0].groupby("speaker_id")["part"].nunique()
    assert (parts0 == 1).all(), f"class-0 speakers in several parts: {list(parts0[parts0 > 1].index)}"
    g1 = rec[rec["class"] == 1].groupby("speaker_id")
    for spk, g in g1:
        if len(g) >= 3:
            assert g["part"].nunique() == 3, f"class-1 speaker {spk} not in all parts"


def summary(split: dict, recordings: pd.DataFrame) -> pd.DataFrame:
    """Recordings and speakers per part and class."""
    rows = []
    for p in PARTS:
        r = recordings[recordings["recording"].isin(split[p])]
        for c in (0, 1):
            rc = r[r["class"] == c]
            rows.append({"part": p, "class": c, "recordings": len(rc),
                         "speakers": rc["speaker_id"].nunique()})
    return pd.DataFrame(rows).pivot(index="part", columns="class").loc[list(PARTS)]


def load_split(split_dir=SPLIT_DIR) -> dict:
    return {p: (Path(split_dir) / f"{p}.txt").read_text().split() for p in PARTS}


def save_split(split: dict, split_dir=SPLIT_DIR) -> None:
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    for p in PARTS:
        (split_dir / f"{p}.txt").write_text("\n".join(sorted(split[p])) + "\n")


def get_split(index: pd.DataFrame = None, split_dir=SPLIT_DIR, force=False) -> dict:
    """Load the split from disk, or create and save it if it does not exist.

    ``index`` is not needed any more (the split is made on metadata.csv); the
    argument is kept so that existing calls ``get_split(index)`` still work.
    """
    split_dir = Path(split_dir)
    if not force and all((split_dir / f"{p}.txt").exists() for p in PARTS):
        return load_split(split_dir)
    rec = load_recordings()
    pinned = long_recordings()
    split = make_split(rec, pinned=pinned)
    if pinned:
        print(f"long class-1 sessions pinned to train: {sorted(pinned)}")
    check_split(split, rec)
    save_split(split, split_dir)
    print(f"created new split -> {split_dir}")
    return split


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="create the split again")
    a = ap.parse_args()
    s = get_split(force=a.force)
    rec = load_recordings()
    check_split(s, rec)
    print(summary(s, rec).to_string())
