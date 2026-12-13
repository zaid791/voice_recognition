"""Figures of the P4 section of the report (run from the repo root):

    python report/figures/make_p4_figures.py

Reads results/p4_robustness.csv (final split, PR #31) and writes report/figures/p4_robustness.pdf.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).parent
MODELS = {  # fixed categorical order, colour follows the model
    "p4_aug_noise_shift": ("final CNN (noise+shift aug.)", "#257de0", "o"),
    "p4_adamw_wd1e-2": ("CNN, no augmentation", "#f47230", "s"),
    "p4_resnet18_finetune": ("ResNet18 fine-tuned", "#00b894", "^"),
    "p4_resnet18_scratch": ("ResNet18 from scratch", "#f2a600", "D"),
}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#9c9c9c", "lines.linewidth": 2, "lines.markersize": 5})

rob = pd.read_csv("results/p4_robustness.csv").set_index(["model", "scenario"])
noise = [("clean", "clean"), ("white_20dB", "20"), ("white_10dB", "10"), ("white_5dB", "5"), ("white_0dB", "0")]
reverb = [("clean", "none"), ("reverb_0.3s", "0.3"), ("reverb_0.6s", "0.6"), ("reverb_1.0s", "1.0")]

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
for m, (label, colour, marker) in MODELS.items():
    ax[0].plot([t for _, t in noise], [rob.loc[(m, s), "EER"] for s, _ in noise],
               color=colour, marker=marker, label=label)
    ax[1].plot([t for _, t in reverb], [rob.loc[(m, s), "FAR"] for s, _ in reverb],
               color=colour, marker=marker)
ax[0].set(title="White noise: EER", xlabel="SNR (dB)", ylabel="EER", ylim=(0, 0.5))
ax[1].set(title="Reverberation: FAR (strangers accepted)", xlabel="RT60 (s)", ylabel="FAR", ylim=(0, 0.5))
fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(OUT / "p4_robustness.pdf", bbox_inches="tight")
print("->", OUT / "p4_robustness.pdf")
