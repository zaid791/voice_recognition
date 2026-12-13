"""Figures of the P1 (Data) section of the report (run from the repo root):

    python report/figures/make_p1_figures.py

Reads data/metadata.csv and wav durations, and writes report/figures/p1_dataset.pdf.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import soundfile as sf

OUT = Path(__file__).parent

plt.rcParams.update({
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6,
    "axes.edgecolor": "#9c9c9c",
})

df = pd.read_csv("data/metadata.csv", sep="|", dtype={"speaker_id": str, "audio_number": str})
df["min"] = [sf.info(f).duration / 60.0 for f in df["file"]]

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))

# Left: total recording minutes per class (with LibriSpeech vs Own breakdown for Class 0)
c0 = df[df["class"] == 0]
c0_libri = c0[c0["speaker_id"].str.isdigit()]["min"].sum()
c0_own = c0[~c0["speaker_id"].str.isdigit()]["min"].sum()
c1_total = df[df["class"] == 1]["min"].sum()

x_labels = ["Class 0\n(not allowed)", "Class 1\n(allowed)"]
ax[0].bar(x_labels[0], c0_libri, width=0.45, color="#5c6bc0", label="LibriSpeech (public)")
ax[0].bar(x_labels[0], c0_own, width=0.45, bottom=c0_libri, color="#9fa8da", label="Own / YouTube (matched)")
ax[0].bar(x_labels[1], c1_total, width=0.45, color="#26a69a", label="Class 1 (allowed)")

ax[0].text(0, c0_libri + c0_own + 4, f"{c0_libri + c0_own:.1f} min", ha="center", va="bottom", fontweight="bold")
ax[0].text(1, c1_total + 4, f"{c1_total:.1f} min", ha="center", va="bottom", fontweight="bold")
ax[0].set(title="Recording minutes per class", ylabel="Minutes", ylim=(0, (c0_libri + c0_own) * 1.18))
ax[0].legend(frameon=False, fontsize=7, loc="upper right")

# Right: recording minutes per allowed speaker (Class 1)
c1_spk = df[df["class"] == 1].groupby("speaker_id")["min"].sum().sort_values(ascending=False)
bars = ax[1].bar(c1_spk.index, c1_spk.values, width=0.55, color="#26a69a")
for bar in bars:
    ax[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.25,
        f"{bar.get_height():.1f}",
        ha="center", va="bottom", fontsize=7, fontweight="bold",
    )
ax[1].set(title="Recording minutes per speaker (Class 1)", ylabel="Minutes", ylim=(0, c1_spk.max() * 1.22))
ax[1].tick_params(axis="x", rotation=15)

fig.tight_layout()
fig.savefig(OUT / "p1_dataset.pdf", bbox_inches="tight")
print("->", OUT / "p1_dataset.pdf")
