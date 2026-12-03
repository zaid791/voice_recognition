"""Builds notebooks/03_eda_dataset.ipynb and 04_model_exploration.ipynb from code cells.

Kept as a script so the notebooks can be regenerated after the data changes:
    python notebooks/build_p2_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/03_eda_dataset.ipynb notebooks/04_model_exploration.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SETUP = """import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")  # all paths are relative to the repo root
sys.path.insert(0, os.getcwd())
import hashlib
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {0: "#6b7280", 1: "#2563eb"}
CLASS_NAME = {0: "not allowed (0)", 1: "allowed (1)"}
pd.set_option("display.width", 140)"""

eda = [
    md("""# 03 · EDA of the new dataset (Milestone 2)

Task: **class 1 = allowed** (Damian, Inigo, Mohammed, Obama, Ulyana, Victor), **class 0 = everyone else**.

This notebook describes the data the models are trained on and motivates the preprocessing choices
of experiments **#1** (augmentation, silence removal) and **#2** (excerpt length, normalization):

1. recordings, speakers, durations
2. recording sources (format, sample rate) – possible shortcuts
3. duplicates
4. effect of silence removal and of the excerpt length
5. the speaker / session split
6. statistics of the spectrograms (→ normalization)
7. what the augmentations look like

Prerequisite: `python -m src.preprocessing.preprocess variants`"""),
    code(SETUP),
    md("## 1. Recordings and speakers"),
    code("""meta = pd.read_csv("data/metadata.csv", sep="|", dtype={"speaker_id": str})
meta["recording"] = meta["file"].map(lambda f: Path(f).stem)
info = [sf.info(f) for f in meta["file"]]
meta["duration_s"] = [i.duration for i in info]
meta["sample_rate"] = [i.samplerate for i in info]
meta["channels"] = [i.channels for i in info]
raw_ext = {p.stem: p.suffix.lower() for p in Path("data/raw").iterdir()}
meta["raw_format"] = meta["recording"].map(raw_ext).fillna("wav (public dataset)")
# source: our own recordings (phone / messenger, in data/raw) vs. the public dataset (only in data/wav)
meta["source"] = np.where(meta["recording"].isin(raw_ext), "own recording", "public dataset")

summary = meta.groupby("class").agg(recordings=("file", "count"), speakers=("speaker_id", "nunique"),
                                    total_min=("duration_s", lambda s: s.sum() / 60),
                                    mean_s=("duration_s", "mean"), median_s=("duration_s", "median"),
                                    min_s=("duration_s", "min"), max_s=("duration_s", "max"))
summary.index = summary.index.map(CLASS_NAME)
summary.round(1)"""),
    code("""fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
s = meta.groupby("class").agg(n=("file", "count"), mins=("duration_s", lambda d: d.sum() / 60),
                              spk=("speaker_id", "nunique"))
for a, col, title in zip(ax, ["n", "mins", "spk"], ["recordings", "minutes of audio", "speakers"]):
    a.bar([CLASS_NAME[c] for c in s.index], s[col], color=[COLORS[c] for c in s.index])
    a.set_title(title)
    for i, v in enumerate(s[col]):
        a.text(i, v, f"{v:.0f}", ha="center", va="bottom")
plt.tight_layout(); plt.show()"""),
    md("""### Class 1: who is allowed

The class-1 data is dominated by one speaker. A model could reach a low FRR mostly by learning
Damian's voice, so FRR should also be checked **per speaker** (done in notebook 04)."""),
    code("""c1 = meta[meta["class"] == 1].groupby("speaker_id").agg(recordings=("file", "count"),
                                                            minutes=("duration_s", lambda d: d.sum() / 60))
c1["share_of_class_1"] = (c1["minutes"] / c1["minutes"].sum()).map("{:.0%}".format)
c1.sort_values("minutes", ascending=False).round(1)"""),
    md("""### Class 0: many speakers, very uneven

A few speakers have many recordings (numeric IDs from the public dataset, plus our own recordings),
most have only one or two. The speaker split balances *recordings*, not speakers."""),
    code("""c0 = meta[meta["class"] == 0].groupby("speaker_id").size()
print(f"class-0 speakers: {len(c0)},  with 1 recording: {(c0 == 1).sum()},  with >= 10: {(c0 >= 10).sum()}")
fig, ax = plt.subplots(figsize=(8, 3))
ax.hist(c0, bins=np.arange(0.5, c0.max() + 1.5), color=COLORS[0])
ax.set_xlabel("recordings per speaker"); ax.set_ylabel("speakers"); ax.set_title("class 0: recordings per speaker")
plt.show()"""),
    code("""fig, ax = plt.subplots(figsize=(10, 3.4))
bins = np.arange(0, min(meta.duration_s.max(), 40) + 1, 1)
for c in (0, 1):
    ax.hist(meta[meta["class"] == c].duration_s.clip(upper=40), bins=bins, alpha=.7,
            label=CLASS_NAME[c], color=COLORS[c], density=True)
for x in (1, 2, 3, 5):
    ax.axvline(x, ls=":", c="k", lw=.8)
ax.set_xlabel("recording length in s (clipped at 40)"); ax.set_ylabel("density"); ax.legend()
ax.set_title("Recording length (dotted: tested excerpt lengths 1 / 2 / 3 / 5 s)")
plt.show()"""),
    md("""## 2. Recording sources – possible shortcuts

If one class mostly comes from one device or codec, the CNN can learn the **recording channel**
instead of the voice. The tables show where the recordings come from and their original
format / sample rate."""),
    code("""pd.crosstab(meta["class"].map(CLASS_NAME), meta["source"], margins=True)"""),
    code("""pd.crosstab([meta["class"].map(CLASS_NAME), meta["raw_format"]], meta["sample_rate"], margins=True)"""),
    code("""pd.crosstab(meta[meta["class"] == 1]["speaker_id"], meta[meta["class"] == 1]["raw_format"])"""),
    md("""**Important:** about 90 % of class 0 comes from the public dataset (clean read speech, 16 kHz),
while class 1 consists **only** of our own phone / messenger recordings (48 kHz, Opus / m4a).
All audio is resampled to 16 kHz, which removes the sample rate as a direct feature, but
the recording channel (microphone, room, codec, speaking style) still differs between the classes.
The CNN could learn "own recording → allowed" instead of the voice.

Consequences:
- FAR must be reported **separately for class-0 own recordings** (strangers recorded like us) –
  that is the realistic case at the door (notebook 04);
- noise augmentation (#1) partly masks channel differences;
- P1 could add more class-0 recordings made with our phones."""),
    md("## 3. Duplicates\n\nIdentical files (same MD5) would leak between train and test."),
    code("""meta["md5"] = meta["file"].map(lambda f: hashlib.md5(Path(f).read_bytes()).hexdigest())
dups = meta[meta["md5"].duplicated(keep=False)].sort_values("md5")
print(f"identical wav files: {len(dups)}")
dups[["recording", "class", "speaker_id", "md5"]].head(20)"""),
    code("""# identical audio content after decoding (catches the same audio stored in different files)
def audio_hash(f, n=16000 * 5):
    y, _ = sf.read(f, dtype="float32", frames=n)
    y = y if y.ndim == 1 else y.mean(1)
    return hashlib.md5(np.round(y, 3).tobytes()).hexdigest()
meta["audio_md5"] = meta["file"].map(audio_hash)
same = meta[meta["audio_md5"].duplicated(keep=False)].sort_values("audio_md5")
print(f"recordings whose first 5 s are identical: {len(same)}")
same[["recording", "class", "speaker_id", "duration_s"]].head(20)"""),
    md("""## 4. Silence removal and excerpt length

`preprocess.py` removes everything more than 30 dB below the peak. The table shows how much audio
that removes, and how many clips / recordings each variant (#1, #2) produces."""),
    code("""from src.preprocessing.preprocess import SR, remove_silence
import librosa
n = int(meta["class"].value_counts().min())  # same number of recordings per class
sample = meta.groupby("class").sample(n=n, random_state=42)
kept = []
for f in sample["file"]:
    y, _ = librosa.load(f, sr=SR, mono=True)
    kept.append(len(remove_silence(y)) / max(len(y), 1))
sample["kept"] = kept
print("share of audio kept after silence removal (random sample, same size per class):")
sample.groupby(sample["class"].map(CLASS_NAME))["kept"].describe()[["mean", "25%", "50%", "75%"]].round(2)"""),
    code("""from src.preprocessing.preprocess import variant_dirs, CLIP_LENGTHS
rows = []
for sec in CLIP_LENGTHS:
    for sil in (True, False):
        _, sd = variant_dirs("data", sec, sil)
        if not (sd / "index.csv").exists():
            continue
        ix = pd.read_csv(sd / "index.csv", sep="|", dtype={"speaker_id": str})
        rows.append({"clip_s": sec, "silence": "removed" if sil else "kept",
                     "clips": len(ix), "clips class 1": int((ix["class"] == 1).sum()),
                     "recordings used": ix["recording"].nunique(),
                     "recordings lost": len(meta) - ix["recording"].nunique(),
                     "clips / recording": round(len(ix) / ix["recording"].nunique(), 1)})
variants = pd.DataFrame(rows)
variants"""),
    md("""- Shorter excerpts give **more** (but less informative) training samples; 5 s clips lose recordings
  that are too short after silence removal.
- Keeping silence gives ~20 % more clips, but part of every clip is empty; with zero-padding the
  silent frames carry no speaker information.
- Because the number of clips changes with the clip length, results of #2 compare *different
  training-set sizes* as well – worth a sentence in the report."""),
    md("## 5. Speaker / session split"),
    code("""from src.model.split import load_split, load_recordings, summary, check_split, PARTS
split = load_split(); rec = load_recordings()
check_split(split, rec)
print("checks passed: no class-0 speaker in two parts, every class-1 speaker in train/val/test")
summary(split, rec)"""),
    code("""part_of = {r: p for p in PARTS for r in split[p]}
c1 = rec[rec["class"] == 1].assign(part=lambda d: d["recording"].map(part_of))
pd.crosstab(c1["speaker_id"], c1["part"])[list(PARTS)]"""),
    md("""**Class 0 is split by speaker** → the test set measures FAR on voices the model has never heard
(that is the real situation at the door). **Class 1 is split by recording within each speaker** → the
allowed people are known, but test recordings are new sessions. The split is built on
`metadata.csv`, so it is identical for all preprocessing variants."""),
    md("## 6. Spectrogram statistics"),
    code("""from src.model.dataset import load_index
idx = load_index("data/spectrograms")
S = np.stack([np.load("data/spectrograms/" + f) for f in idx["file"]])  # (N, 64, frames)
print("spectrograms:", S.shape, " (clips, mel bands, frames)")
idx["mean_db"] = S.mean(axis=(1, 2))
idx["std_db"] = S.std(axis=(1, 2))
idx["silent_frames"] = (S.max(axis=1) <= -79).mean(axis=1)  # padded / silent frames
idx.groupby(idx["class"].map(CLASS_NAME))[["mean_db", "std_db", "silent_frames"]].describe().T.round(2)"""),
    code("""fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
for c in (0, 1):
    m = S[idx["class"] == c]
    prof = m.mean(axis=(0, 2)); sd = m.mean(axis=2).std(0)
    ax[0].plot(prof, color=COLORS[c], lw=2, label=CLASS_NAME[c])
    ax[0].fill_between(range(64), prof - sd, prof + sd, color=COLORS[c], alpha=.15)
    ax[1].hist(idx.loc[idx["class"] == c, "mean_db"], bins=40, alpha=.7, color=COLORS[c],
               density=True, label=CLASS_NAME[c])
ax[0].set_xlabel("mel band (low → high frequency)"); ax[0].set_ylabel("dB"); ax[0].legend()
ax[0].set_title("mean spectral profile ± std over clips")
ax[1].set_xlabel("mean dB of a clip"); ax[1].set_title("overall level per clip"); ax[1].legend()
plt.tight_layout(); plt.show()"""),
    code("""lvl = idx.groupby(["class", "speaker_id"])["mean_db"].agg(["mean", "count"])
top = lvl[lvl["count"] >= 20].sort_values("mean")
fig, ax = plt.subplots(figsize=(12, 3.4))
ax.bar(range(len(top)), top["mean"], color=[COLORS[c] for c in top.index.get_level_values(0)])
ax.set_xticks(range(len(top))); ax.set_xticklabels(top.index.get_level_values(1), rotation=70, fontsize=8)
ax.set_ylabel("mean dB"); ax.set_title("mean level per speaker (speakers with ≥ 20 clips)")
plt.show()"""),
    md("""The overall level differs clearly **between speakers / recording setups**, not only between
classes. This is what experiment #2 tests:

- **per-clip** normalization removes the level completely → the model must use the spectral *shape*;
- **global** normalization keeps the level differences → the model *can* use them, which may help on
  this data but is a shortcut that would not generalize to a new microphone;
- **global per band** additionally equalizes the frequency bands."""),
    code("""ex = idx.groupby(["class", "speaker_id"]).head(1)
ex = pd.concat([ex[ex["class"] == 0].sample(4, random_state=1), ex[ex["class"] == 1].head(4)])
fig, axes = plt.subplots(2, 4, figsize=(15, 5), sharey=True)
for a, (_, row) in zip(axes.ravel(), ex.iterrows()):
    a.imshow(np.load("data/spectrograms/" + row.file), origin="lower", aspect="auto", cmap="magma")
    a.set_title(f"class {row['class']} · {row.speaker_id}", fontsize=9)
for a in axes[:, 0]:
    a.set_ylabel("mel band")
for a in axes[1]:
    a.set_xlabel("frame (16 ms)")
plt.tight_layout(); plt.show()"""),
    md("## 7. Augmentations (experiment #1)\n\nOne class-1 clip with each augmentation (training set only)."),
    code("""from src.preprocessing.augment import add_noise, time_shift, spec_augment, Augmenter
from src.preprocessing.preprocess import mel_spectrogram
from src.model.dataset import normalize_spec
np.random.seed(0)
row = idx[idx["class"] == 1].iloc[0]
y, _ = sf.read("data/clips/" + row.file.replace(".npy", ".wav"), dtype="float32")
other = idx[idx["class"] == 0].iloc[0]
y2, _ = sf.read("data/clips/" + other.file.replace(".npy", ".wav"), dtype="float32")
norm = lambda s: normalize_spec(s, "clip")
views = {
    "original": norm(mel_spectrogram(y)),
    "noise (SNR 10 dB)": norm(mel_spectrogram(add_noise(y, 10))),
    "time shift": norm(mel_spectrogram(time_shift(y, .5))),
    "SpecAugment": spec_augment(norm(mel_spectrogram(y)), 2, 8, 2, 20),
    "mixup (λ = 0.6 with a class-0 clip)": 0.6 * norm(mel_spectrogram(y)) + 0.4 * norm(mel_spectrogram(y2)),
}
fig, axes = plt.subplots(1, 5, figsize=(18, 3.2), sharey=True)
for a, (t, s) in zip(axes, views.items()):
    a.imshow(s, origin="lower", aspect="auto", cmap="magma"); a.set_title(t, fontsize=9)
plt.tight_layout(); plt.show()"""),
    md("""## Summary

- **938 recordings, 115 speakers**: 821 recordings / 109 speakers in class 0, 117 recordings /
  6 speakers in class 1 → strong imbalance (≈ 1 : 7 in recordings), handled with a class-weighted loss.
- Class 1 is dominated by **Damian (44 % of the recordings, 29 % of the audio)** → report FRR per
  speaker as well.
- **~90 % of class 0 is from the public dataset, class 1 is 100 % own recordings** → risk of a
  **channel shortcut**. FAR has to be checked on class-0 own recordings separately (notebook 04).
- No duplicates found (neither identical files nor identical decoded audio).
- Silence removal keeps ~75 % (class 1) / ~85 % (class 0) of the audio.
- **Split:** class 0 by speaker (unknown impostors in val/test), class 1 by recording within each
  speaker; checked automatically (`check_split`).
- 3 s clips lose 16 recordings (too short after silence removal), 5 s clips lose 50.
- Class 1 clips are on average ~3 dB quieter than class 0, and the level differs between speakers
  → **level differences** motivate comparing per-clip vs. global normalization (#2).
- Results of the experiments: `results/p2_experiments.csv` and notebook 04."""),
]

nb = nbf.v4.new_notebook(cells=eda, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/03_eda_dataset.ipynb")
print("written notebooks/03_eda_dataset.ipynb")


# =====================================================================
# 04 · model-based exploration
# =====================================================================
explore = [
    md("""# 04 · Model-based data exploration (Milestone 2)

Data exploration does not stop after the EDA: a trained network can be used to look at the data
again. This notebook uses the **baseline model** of experiment #1/#2
(`models/p2_baseline.pt`: SimpleCNN, 3 s clips, silence removed, per-clip normalization) and asks:

1. Where does the model fail – per speaker, per data source, per recording?
2. Which samples are the **hardest** (highest loss), and which are **learned early / late**?
3. Which samples look **similar from the model's perspective** (embeddings of the last hidden layer)?

When P3/P4 have the final models, set `MODEL` below to the best one and re-run the notebook.

Prerequisite: `python -m src.preprocessing.preprocess all` and `python -m src.preprocessing.experiments`
(or `python -m src.model.train --name p2_baseline`)."""),
    code(SETUP + """
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from src.model.cnn import SimpleCNN
from src.model.dataset import SpectrogramDataset, load_index, compute_norm_stats
from src.model.split import load_split, PARTS
from src.model.metrics import compute_metrics
from src.model.utils import set_seed, SEED

MODEL = Path("models/p2_baseline.pt")
SPEC = Path("data/spectrograms")
if not MODEL.exists():  # train the baseline if it is missing (~3 min on a laptop CPU)
    from src.model.train import run
    run(name=MODEL.stem, verbose=False)
ckpt = torch.load(MODEL, weights_only=False)
cfg = ckpt.get("config", {"norm": "clip"})
model = SimpleCNN(input_shape=tuple(ckpt["input_shape"])); model.load_state_dict(ckpt["state_dict"]); model.eval()
print(f"model {MODEL} (best epoch {ckpt['epoch']}), config {cfg}")

idx = load_index(SPEC)
split = load_split()
idx["part"] = idx["recording"].map({r: p for p in PARTS for r in split[p]})
raw = {p.stem for p in Path("data/raw").iterdir()}
idx["source"] = np.where(idx["recording"].isin(raw), "own recording", "public dataset")
idx = idx.dropna(subset=["part"]).reset_index(drop=True)
print(idx.groupby(["part", "class"]).size().unstack())"""),
    md("## 1. Predictions, loss and embeddings for every clip"),
    code("""@torch.no_grad()
def forward_all(model, ds, bs=128):
    \"\"\"Probability of class 1, loss and the 84-d embedding (output of the last hidden layer).\"\"\"
    probs, losses, embs = [], [], []
    for x, y in DataLoader(ds, batch_size=bs):
        h = model._features(x)
        h = F.relu(model.fc1(h)); h = F.relu(model.fc2(h))
        logits = model.fc3(h)
        probs.append(logits.softmax(1)[:, 1]); embs.append(h)
        losses.append(F.cross_entropy(logits, y, reduction="none"))
    return torch.cat(probs).numpy(), torch.cat(losses).numpy(), torch.cat(embs).numpy()

stats = ckpt.get("norm_stats")
ds = SpectrogramDataset(idx, SPEC, norm=cfg.get("norm", "clip"), stats=stats)
idx["p1"], idx["loss"], E = forward_all(model, ds)
idx["pred"] = (idx["p1"] >= 0.5).astype(int)
idx["correct"] = idx["pred"] == idx["class"]
pd.DataFrame({p: compute_metrics(g["class"], g["pred"]) for p, g in idx.groupby("part")}).T.loc[list(PARTS)].round(3)"""),
    md("""### Clip level vs. recording level

At the door, the system hears a person for a few seconds and can average over several clips.
Averaging the class-1 probability over all clips of a recording shows how much this helps."""),
    code("""rec = idx.groupby(["part", "recording"]).agg(cls=("class", "first"), p1=("p1", "mean"),
                                              speaker=("speaker_id", "first"), source=("source", "first"),
                                              clips=("file", "count")).reset_index()
rec["pred"] = (rec["p1"] >= 0.5).astype(int)
pd.concat({"clip": pd.DataFrame({p: compute_metrics(g["class"], g["pred"]) for p, g in idx.groupby("part")}).T,
           "recording (mean prob.)": pd.DataFrame({p: compute_metrics(g["cls"], g["pred"]) for p, g in rec.groupby("part")}).T},
          axis=1).loc[list(PARTS)].round(3)"""),
    md("""## 2. Where does the model fail?

### FRR per allowed speaker
Class 1 is dominated by Damian. If FRR is low only for him, the model has learned *one* voice."""),
    code("""c1 = idx[idx["class"] == 1]
frr = c1.groupby(["speaker_id", "part"])["correct"].apply(lambda s: 1 - s.mean()).unstack()[list(PARTS)]
frr["clips (test)"] = c1[c1["part"] == "test"].groupby("speaker_id").size()
frr.round(2)"""),
    md("""### FAR by data source (shortcut check)

EDA (notebook 03): ~90 % of class 0 is from the public dataset, class 1 is only own recordings.
If FAR is much higher for **class-0 own recordings**, the model partly uses the recording channel
("recorded by us → allowed") instead of the voice."""),
    code("""c0 = idx[idx["class"] == 0]
far = c0.groupby(["source", "part"]).agg(FAR=("pred", "mean"), clips=("pred", "size")).unstack()
far.round(3)"""),
    code("""fig, ax = plt.subplots(figsize=(9, 3.4))
bins = np.linspace(0, 1, 26)
for (lab, g), col in zip([("class 0 · public dataset", c0[c0.source == "public dataset"]),
                          ("class 0 · own recording", c0[c0.source == "own recording"]),
                          ("class 1", c1)], ["#9ca3af", "#f59e0b", COLORS[1]]):
    g = g[g["part"] != "train"]
    ax.hist(g["p1"], bins=bins, alpha=.6, density=True, label=f"{lab} (n={len(g)})", color=col)
ax.axvline(.5, c="k", ls="--", lw=1); ax.set_xlabel("predicted probability of class 1 (val + test)")
ax.set_ylabel("density"); ax.legend(); ax.set_title("Model confidence by group")
plt.show()"""),
    md("""### False acceptances in val / test

Which strangers get in? Listed per speaker, with the share of their clips that were accepted."""),
    code("""fa = c0[c0["part"] != "train"].groupby(["speaker_id", "source", "part"]).agg(
    accepted=("pred", "mean"), clips=("pred", "size"), mean_p1=("p1", "mean"))
fa[fa["accepted"] > 0].sort_values("accepted", ascending=False).head(15).round(2)"""),
    md("""## 3. Hardest samples

The clips with the **highest loss** in val + test. These are either genuinely ambiguous voices,
bad recordings (noise, music, almost silent) or labeling errors – worth listening to
(the wav is in `data/clips/`)."""),
    code("""hard = idx[idx["part"] != "train"].sort_values("loss", ascending=False).head(12)
hard[["file", "class", "speaker_id", "source", "part", "p1", "loss"]].round(3)"""),
    code("""fig, axes = plt.subplots(2, 6, figsize=(18, 5), sharey=True)
for a, (_, r) in zip(axes.ravel(), hard.iterrows()):
    a.imshow(np.load(SPEC / r.file), origin="lower", aspect="auto", cmap="magma")
    a.set_title(f"{r.speaker_id} · cls {r['class']} · p1={r.p1:.2f}", fontsize=8)
    a.set_xticks([])
plt.suptitle("Hardest val/test clips (highest loss)"); plt.tight_layout(); plt.show()"""),
    code("""# hardest recordings in the TRAINING set: high training loss after training = the model could
# not even fit them -> candidates for label errors or broken audio (feedback for P1)
tr = idx[idx["part"] == "train"].groupby("recording").agg(cls=("class", "first"), speaker=("speaker_id", "first"),
                                                          mean_loss=("loss", "mean"), p1=("p1", "mean"))
tr.sort_values("mean_loss", ascending=False).head(10).round(3)"""),
    md("""### Samples learned early vs. late

The baseline is retrained for 15 epochs while recording, after every epoch, whether each training
clip is classified correctly. **Learning epoch** = first epoch after which the clip stays correct.
Clips learned in epoch 1 are "easy"; clips that are never stable are the hard / noisy ones."""),
    code("""from src.model.train import predict
set_seed(SEED)
tr_idx = idx[idx["part"] == "train"].reset_index(drop=True)
tr_ds = SpectrogramDataset(tr_idx, SPEC, norm="clip")
g = torch.Generator().manual_seed(SEED)
loader = DataLoader(tr_ds, batch_size=16, shuffle=True, generator=g)
eval_loader = DataLoader(tr_ds, batch_size=128)
m = SimpleCNN(input_shape=tuple(ckpt["input_shape"]))
counts = np.bincount(tr_ds.labels, minlength=2)
crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32))
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
EPOCHS = 15
correct = np.zeros((EPOCHS, len(tr_ds)), dtype=bool)
for ep in range(EPOCHS):
    m.train()
    for x, y in loader:
        opt.zero_grad(); crit(m(x), y).backward(); opt.step()
    yt, yp = predict(m, eval_loader, "cpu")
    correct[ep] = yt == yp

def learn_epoch(col):
    \"\"\"first epoch (1-based) from which the sample stays correct; EPOCHS+1 = never stable\"\"\"
    for e in range(EPOCHS):
        if col[e:].all():
            return e + 1
    return EPOCHS + 1
tr_idx["learn_epoch"] = [learn_epoch(correct[:, i]) for i in range(len(tr_ds))]
tr_idx["flips"] = np.abs(np.diff(correct.astype(int), axis=0)).sum(0)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
for c in (0, 1):
    v = tr_idx.loc[tr_idx["class"] == c, "learn_epoch"]
    ax[0].hist(v, bins=np.arange(.5, EPOCHS + 2.5), alpha=.7, density=True, color=COLORS[c], label=CLASS_NAME[c])
ax[0].set_xlabel(f"learning epoch ({EPOCHS + 1} = never stable)"); ax[0].set_ylabel("share of clips"); ax[0].legend()
ax[0].set_title("When is a training clip learned?")
ax[1].plot(range(1, EPOCHS + 1), correct[:, tr_ds.labels == 0].mean(1), color=COLORS[0], label=CLASS_NAME[0])
ax[1].plot(range(1, EPOCHS + 1), correct[:, tr_ds.labels == 1].mean(1), color=COLORS[1], label=CLASS_NAME[1])
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("training accuracy"); ax[1].legend(); ax[1].set_title("Accuracy per class during training")
plt.tight_layout(); plt.show()"""),
    code("""lv = tr_idx.groupby(["class", "speaker_id"]).agg(clips=("file", "count"), mean_learn_epoch=("learn_epoch", "mean"),
                                                never_stable=("learn_epoch", lambda s: (s > EPOCHS).mean()),
                                                flips=("flips", "mean"))
print("speakers learned latest (clips >= 10):")
lv[lv["clips"] >= 10].sort_values("mean_learn_epoch", ascending=False).head(10).round(2)"""),
    md("""## 4. Similar samples from the model's perspective

Every clip is represented by the 84 activations of the last hidden layer (`fc2`). Clips with
similar activations "look the same" to the network. PCA / t-SNE project these embeddings to 2-D."""),
    code("""from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
ev = idx[idx["part"] != "train"].index.to_numpy()   # val + test
Z = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca").fit_transform(E[ev])
sub = idx.loc[ev].assign(z0=Z[:, 0], z1=Z[:, 1])
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for c in (0, 1):
    s = sub[sub["class"] == c]
    ax[0].scatter(s.z0, s.z1, s=6, alpha=.6, color=COLORS[c], label=CLASS_NAME[c])
ax[0].set_title("t-SNE of embeddings · by class"); ax[0].legend()
for lab, col in [("public dataset", "#9ca3af"), ("own recording", "#f59e0b")]:
    s = sub[(sub["class"] == 0) & (sub.source == lab)]
    ax[1].scatter(s.z0, s.z1, s=6, alpha=.6, color=col, label=f"class 0 · {lab}")
s = sub[sub["class"] == 1]; ax[1].scatter(s.z0, s.z1, s=6, alpha=.6, color=COLORS[1], label="class 1")
ax[1].set_title("· by source"); ax[1].legend()
cmap = plt.get_cmap("tab10")
for i, (spk, s) in enumerate(sub[sub["class"] == 1].groupby("speaker_id")):
    ax[2].scatter(s.z0, s.z1, s=10, color=cmap(i), label=spk)
ax[2].scatter(sub[sub["class"] == 0].z0, sub[sub["class"] == 0].z1, s=3, color="#e5e7eb", zorder=0)
ax[2].set_title("· class-1 speakers (grey: class 0)"); ax[2].legend(fontsize=8)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()"""),
    md("""### Nearest neighbours of the mistakes

For each misclassified val/test clip, the most similar **training** clips (cosine similarity of the
embeddings). If a false acceptance's neighbours are all one allowed speaker, that stranger simply
sounds like (or was recorded like) this person."""),
    code("""tri = idx[idx["part"] == "train"].index.to_numpy()
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
wrong = idx.loc[ev][~idx.loc[ev, "correct"]].sort_values("loss", ascending=False).head(10)
rows = []
for i, r in wrong.iterrows():
    sim = En[tri] @ En[i]
    nn_ = idx.loc[tri[np.argsort(-sim)[:5]]]
    rows.append({"clip": r.file, "class": r["class"], "speaker": r.speaker_id, "p1": round(r.p1, 2),
                 "5 nearest train clips (speaker/class)": ", ".join(f"{a}/{b}" for a, b in zip(nn_.speaker_id, nn_["class"])),
                 "mean sim": round(float(np.sort(sim)[-5:].mean()), 3)})
pd.DataFrame(rows)"""),
    code("""# speaker similarity: mean embedding per speaker, cosine similarity between the allowed speakers
# and the class-0 speakers closest to them (val + test)
cent = pd.DataFrame(En).groupby([idx["class"], idx["speaker_id"]]).mean()
cent = cent.div(np.linalg.norm(cent.values, axis=1), axis=0)
a1, a0 = cent.loc[1], cent.loc[0]
a0 = a0[a0.index.isin(idx.loc[ev][idx.loc[ev, "class"] == 0].speaker_id)]
simm = pd.DataFrame(a1.values @ a0.values.T, index=a1.index, columns=a0.index)
pd.DataFrame({"closest class-0 speaker": simm.idxmax(1), "cosine": simm.max(1).round(3),
              "2nd": simm.apply(lambda r: r.nlargest(2).index[-1], axis=1)})"""),
    md("""## Summary

*(fill in after the final models are trained – the numbers above are for the SimpleCNN baseline)*

- clip vs. recording level: how much does averaging over clips reduce FAR / FRR?
- FRR per speaker: is the model biased towards Damian?
- FAR for class-0 own recordings vs. public dataset: does the model use the recording channel?
- hardest samples / training recordings with high loss: feedback for the data lead (P1);
- embeddings: do the allowed speakers form separate clusters, and which strangers sit inside them?"""),
]
nb = nbf.v4.new_notebook(cells=explore, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/04_model_exploration.ipynb")
print("written notebooks/04_model_exploration.ipynb")
