"""Builds and executes notebooks/05_training_evaluation.ipynb (P4).

The notebook only reads results and trained models, it does not train:
    python -m src.model.p4_experiments --group optim        # technique #4
    python -m src.model.p4_experiments --group mcdropout    # models for #8
    python -m src.model.p4_experiments --group transfer     # technique #10
    python -m src.model.robustness models/p4_<best>.pt models/p4_resnet18_finetune.pt
    python notebooks/build_p4_notebook.py                   # build + execute
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
OUT = Path(__file__).parent / "05_training_evaluation.ipynb"

SETUP = """import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")  # all paths are relative to the repo root
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.model.evaluate import eval_datasets, load_checkpoint, scores_for, threshold_report
from src.model.metrics import compute_eer, far_frr_curve
from src.model.mc_dropout import run_mc, rejection_curve

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 160)
pd.set_option("display.precision", 3)

res = pd.read_csv("results/p4_experiments.csv")
at_eer = res[res["rule"] == "val EER"]

def table(group):
    \"\"\"val / test metrics at the validation EER threshold, one row per run.\"\"\"
    g = at_eer[at_eer["group"] == group]
    wide = g.pivot(index="run", columns="part", values=["macro_f1", "FAR", "FRR", "EER"])
    wide = wide[[(m, p) for m in ("EER", "macro_f1", "FAR", "FRR") for p in ("val", "test")]]
    wide.columns = [f"{p} {m}" for m, p in wide.columns]
    info = g.drop_duplicates("run").set_index("run")[["optimizer", "lr", "weight_decay", "scheduler", "best_epoch"]]
    return info.join(wide).sort_values("val EER")

def history(run):
    return pd.read_csv(f"models/p4_{run}_history.csv")"""

cells = [
    md("""# 05 · Training & evaluation (P4)

This notebook documents the P4 part of the project:

1. **#4 – optimizers, learning-rate schedule, weight decay**
2. **Metrics and the decision threshold** – EER, FAR/FRR curves, threshold chosen on validation
3. **#8 – Monte Carlo dropout** for uncertainty
4. **#10 – transfer learning** (ImageNet-pretrained ResNet18) vs. our CNN
5. **Test scenarios with noise and reverberation**

Common setup of every run: 3 s clips, silence removed, per-clip normalization, no augmentation,
speaker/session split from `data/splits`, seed 42, **30 epochs for every run**, the epoch with the
best validation macro F1 is kept. Architecture: `depth_4` (best model of P3) unless stated otherwise.

**Metrics.** FAR = strangers accepted / all strangers, FRR = allowed people rejected / all allowed
people. The network outputs a score p(allowed); `argmax` is a fixed threshold of 0.5. Because FAR
and FRR should be close, the threshold is set to the **EER point of the validation set** (FAR = FRR)
and applied unchanged to the test set. **EER** itself does not depend on a threshold and is used to
rank models (on validation, so the test set is not used for any choice).

How to reproduce: see the docstring of `notebooks/build_p4_notebook.py`."""),
    code(SETUP),

    md("""## 1. Optimizers, learning-rate schedule, weight decay (#4)

| run | change vs. reference (Adam, lr 1e-3) |
|---|---|
| `adam` | reference |
| `sgd_lr1e-2`, `sgd_lr1e-3` | SGD with momentum 0.9 |
| `adam_wd1e-4` | Adam + L2 weight decay 1e-4 |
| `adamw_wd1e-2` | AdamW (decoupled weight decay) 1e-2 |
| `adam_step` | lr × 0.1 after epochs 10 and 20 |
| `adam_cosine` | cosine annealing from 1e-3 to 0 |
| `adam_plateau` | lr × 0.5 when val F1 does not improve for 3 epochs |

Table: metrics at the validation EER threshold, sorted by validation EER."""),
    code("""t_opt = table("optim")
t_opt"""),
    code("""runs = t_opt.index.tolist()
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for r in runs:
    h = history(r)
    ax[0].plot(h["epoch"], h["train_loss"], label=r)
    ax[1].plot(h["epoch"], h["val_macro_f1"], label=r)
    ax[2].plot(h["epoch"], h["lr"], label=r)
ax[0].set(title="training loss", xlabel="epoch", yscale="log")
ax[1].set(title="validation macro F1 (argmax)", xlabel="epoch", ylim=(0.4, 1))
ax[2].set(title="learning rate", xlabel="epoch", yscale="log")
ax[2].legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.show()"""),
    code("""ax = t_opt[["val EER", "test EER"]].plot.barh(figsize=(7, 3.5), color=["#93c5fd", "#2563eb"])
ax.set(xlabel="EER (lower is better)", ylabel=""); ax.invert_yaxis(); plt.tight_layout(); plt.show()"""),
    md("{{OPTIM_FINDINGS}}"),

    md("""## 2. Decision threshold: argmax vs. validation EER

The best run of section 1 (lowest validation EER) is used from here on. The curves show how FAR and
FRR change with the threshold; the dashed line is the threshold chosen on validation."""),
    code("""BEST = t_opt.index[0]
model, ckpt = load_checkpoint(f"models/p4_{BEST}.pt")
scores = scores_for(model, eval_datasets(ckpt))
rep, thr = threshold_report(scores)
print(f"best run: {BEST}   validation EER threshold: {thr:.3f}")
rep.astype(float).round(3)"""),
    code("""fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for a, part in zip(ax, ("val", "test")):
    t, far, frr = far_frr_curve(*scores[part])
    t = np.clip(t, 0, 1)
    a.plot(t, far, label="FAR (strangers accepted)", color="#dc2626")
    a.plot(t, frr, label="FRR (allowed rejected)", color="#2563eb")
    a.axvline(thr, ls="--", color="k", lw=1, label=f"val EER threshold {thr:.2f}")
    a.axvline(0.5, ls=":", color="gray", lw=1, label="argmax 0.5")
    a.set(title=f"{part}: FAR / FRR vs. threshold", xlabel="threshold on p(allowed)", ylim=(0, 0.6))
ax[0].legend(fontsize=8); plt.tight_layout(); plt.show()"""),
    md("{{THRESHOLD_FINDINGS}}"),

    md("""## 3. Monte Carlo dropout (#8)

MC dropout keeps dropout switched on at test time and passes every clip **30 times** through the
network. The spread of the 30 predictions measures the uncertainty (`std`, predictive `entropy`,
mutual information `mi`). Two models with dropout were trained for 30 epochs: `depth_4` with
dropout 0.1 and 0.25 (the P3 dropout runs had only 5 epochs).

Questions: (a) does averaging 30 passes change the metrics, (b) are wrong decisions more uncertain,
(c) how much do the errors drop if the intercom asks the most uncertain speakers to repeat?"""),
    code("""print(table("mcdropout").to_string())
mc = {}
for run in ("mcd_dropout_01", "mcd_dropout_025"):
    clips, summ, thr_mc = run_mc(f"models/p4_{run}.pt", passes=30)
    mc[run] = (clips, summ, thr_mc)
    print(f"\\n{run}  (threshold {thr_mc:.3f})")
    display(summ.set_index("part").T.round(3))"""),
    code("""MC_RUN = min(mc, key=lambda r: mc[r][1].set_index("part").loc["val", "mc_EER"])
clips, summ, thr_mc = mc[MC_RUN]
test = clips["test"]
wrong = (test["mean"] >= thr_mc).astype(int) != test["label"]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
bins = np.linspace(0, 1, 26)
ax[0].hist(test.loc[~wrong, "entropy"], bins, alpha=.7, density=True, label="correct", color="#2563eb")
ax[0].hist(test.loc[wrong, "entropy"], bins, alpha=.7, density=True, label="wrong", color="#dc2626")
ax[0].set(title=f"{MC_RUN}: predictive entropy (test)", xlabel="entropy (bits)"); ax[0].legend()
ax[1].scatter(test["mean"], test["std"], c=np.where(test["label"] == 1, "#2563eb", "#9ca3af"), s=6)
ax[1].axvline(thr_mc, ls="--", color="k", lw=1)
ax[1].set(title="mean vs. std of the 30 passes (blue = allowed)", xlabel="mean p(allowed)", ylabel="std")
for by, c in (("entropy", "#7c3aed"), ("std", "#059669"), ("mi", "#d97706")):
    rc = rejection_curve(test, thr_mc, by=by)
    ax[2].plot(rc["rejected"] * 100, rc["error"] * 100, marker="o", ms=3, label=by, color=c)
ax[2].set(title="error on the decided clips", xlabel="% most uncertain clips not decided", ylabel="error %")
ax[2].legend(); plt.tight_layout(); plt.show()
rejection_curve(test, thr_mc).round(3)"""),
    md("{{MC_FINDINGS}}"),

    md("""## 4. Transfer learning (#10)

ImageNet-pretrained ResNet18 (11 M parameters, `src/model/transfer.py`); the spectrogram is repeated
to 3 channels. Three modes: **frozen** (only the new last layer is trained, lr 1e-3),
**finetune** (all layers, lr 1e-4), **scratch** (same ResNet18, random weights, lr 1e-3 – separates
the effect of pretraining from the effect of the bigger network). Compared with our best CNN."""),
    code("""ours = table("optim").loc[[BEST]].rename(index={BEST: f"depth_4 ({BEST}, ours)"})
t_tr = pd.concat([table("transfer"), ours]).sort_values("val EER")
t_tr"""),
    code("""fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for r in ["resnet18_frozen", "resnet18_finetune", "resnet18_scratch", BEST]:
    h = history(r)
    ax[0].plot(h["epoch"], h["train_macro_f1"], label=r)
    ax[1].plot(h["epoch"], h["val_macro_f1"], label=r)
ax[0].set(title="train macro F1", xlabel="epoch", ylim=(0.4, 1.01))
ax[1].set(title="validation macro F1", xlabel="epoch", ylim=(0.4, 1.01)); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()"""),
    md("{{TRANSFER_FINDINGS}}"),

    md("""## 5. Test scenarios: noise and reverberation

The clean **test** clips are corrupted (white / pink noise, babble of other speakers, echo, synthetic
room reverberation, `src/model/robustness.py`), turned into spectrograms again and classified with the
threshold chosen on the clean validation set. The models never saw these corruptions in training."""),
    code("""rob = pd.read_csv("results/p4_robustness.csv")
rob.pivot(index="scenario", columns="model", values=["FAR", "FRR", "EER"]).loc[rob["scenario"].unique()].round(3)"""),
    code("""models_r = rob["model"].unique()
fig, ax = plt.subplots(1, len(models_r), figsize=(7 * len(models_r), 4.2), sharey=True, squeeze=False)
for a, m in zip(ax[0], models_r):
    r = rob[rob["model"] == m].set_index("scenario")
    y = np.arange(len(r))
    a.barh(y - 0.2, r["FAR"], 0.4, label="FAR", color="#dc2626")
    a.barh(y + 0.2, r["FRR"], 0.4, label="FRR", color="#2563eb")
    a.set(yticks=y, yticklabels=r.index, title=m, xlabel="error rate"); a.invert_yaxis()
ax[0][0].legend(); plt.tight_layout(); plt.show()"""),
    md("{{ROBUST_FINDINGS}}"),

    md("{{SUMMARY}}"),
]

# Findings, written after the experiments (numbers from results/p4_*.csv).
# Validation has 89 allowed / 487 not-allowed clips, so one allowed clip = 1.1 % FRR:
# differences of 1-2 percentage points between runs are within noise.
FINDINGS = {
    "OPTIM_FINDINGS": """**Findings (#4)**

- **AdamW with decoupled weight decay 1e-2 has the lowest validation EER (0.030)**; on test:
  EER 0.042, macro F1 0.945, FAR 0.027, FRR 0.069. It is used as the best model below.
- Plain Adam is practically as good (val EER 0.044, test EER 0.037). Step and plateau schedules
  change little; cosine annealing peaks early (best epoch 7) and is slightly worse.
- L2 weight decay 1e-4 inside Adam is worse on validation but better on test – an inconsistent
  difference of a few clips, i.e. noise.
- **SGD is clearly worse.** With lr 1e-3 it converges slowly (best epoch 28 of 30, val EER 0.086).
  With lr 1e-2 training **diverged** (see roadblock below).
- Every run reaches train F1 = 1.0: the network still overfits; weight decay helps only a little.

**Roadblock: SGD with lr 1e-2 collapsed to a constant output.** The first epoch had a training loss
of 4.6 (≈ 0.7 for a random guess), after that the loss stayed at 0.69 = ln 2 and the network
predicted the same class for every clip, alternating between "everyone allowed" and "nobody allowed"
from epoch to epoch. Suspected cause: `depth_4` has no batch normalization and He initialization, so
the first large SGD steps (lr 1e-2 with momentum 0.9 → effective step ~0.1) push most ReLUs into the
negative range; they output 0 and get no gradient any more ("dead ReLUs"), so only the bias of the
last layer learns. Adam normalizes the step of every parameter and does not have this problem;
SGD with lr 1e-3 trains normally.""",

    "THRESHOLD_FINDINGS": """**Findings (threshold)**

- With `argmax` FAR and FRR are often far apart (e.g. `adamw_wd1e-2`: FAR 0.057 / FRR 0.017 on
  test). The validation EER threshold moves them closer together, as the project asks for.
- The EER thresholds of the runs vary a lot (0.26 to 0.97): the scores of the networks are **not
  calibrated** probabilities, so a fixed 0.5 is an arbitrary choice.
- A threshold chosen on validation does not transfer perfectly to test (test FAR and FRR are not
  exactly equal), because validation is small and contains other strangers than test.
- For a door, FAR (a stranger gets in) is arguably worse than FRR (an allowed person repeats the
  phrase). The FAR/FRR curve shows the price: moving the threshold up lowers FAR at the cost of FRR.""",

    "MC_FINDINGS": """**Findings (#8)**

- **Wrong decisions are much more uncertain.** Entropy of the MC prediction separates wrong from
  correct test clips with AUROC 0.93 (dropout 0.1) and 0.75 (dropout 0.25); mean entropy of wrong
  clips is 2–3× higher than of correct ones. Standard deviation and mutual information work too,
  entropy is the most reliable.
- **Rejecting uncertain clips:** with dropout 0.1, leaving the 15 % most uncertain test clips
  undecided (the intercom asks to repeat) lowers the error from 10.7 % to 3.2 % (FAR 0.11 → 0.02).
- Averaging 30 passes instead of one deterministic pass improves dropout 0.25 on test (EER
  0.046 → 0.044, F1 0.886 → 0.934) but not dropout 0.1 – no consistent gain.
- **The dropout runs of P3 were too short.** With 30 epochs instead of 5, dropout 0.25 reaches test
  F1 0.926 (P3: 0.558); dropout converges more slowly but does not hurt. Neither dropout model beats
  the best model without dropout (`adamw_wd1e-2`).""",

    "TRANSFER_FINDINGS": """**Findings (#10)**

- **Pretraining does not clearly help.** The fine-tuned ResNet18 (test EER 0.034, FRR 0.000,
  FAR 0.087) is comparable to our CNN, and the same ResNet18 trained from scratch has an even lower
  validation EER (0.020) but a worse test EER (0.063). Differences are within a few clips.
- **Frozen ImageNet features are clearly worse** (test EER 0.155, F1 0.789): filters learned on
  photos do not describe voices well without adapting them to spectrograms.
- Cost: ResNet18 has 11.2 M parameters (our `depth_4`: 0.8 M) and one epoch takes ~6× longer on CPU.
- Conclusion: our small CNN trained from scratch is as good as a pretrained ResNet18 and much
  cheaper, so it stays the model for the demo.""",

    "ROBUST_FINDINGS": """**Findings (noise and reverberation)**

- **Noise makes our CNN reject allowed people**: FRR rises from 0.07 (clean) to 0.72 at white noise
  10 dB and 0.93 at 0 dB, while FAR goes to 0. The EER stays around 0.11–0.17, so the scores still
  rank speakers reasonably – noise mainly **shifts all scores down**, and the clean threshold is
  then too strict.
- **Reverberation makes it accept strangers**: FAR rises from 0.03 to 0.24 (RT60 0.6 s) and 0.31
  (1.0 s). For a door this is the more dangerous failure.
- Babble (other people talking) at 10 dB is handled best (FRR 0.19, FAR 0.05).
- **The fine-tuned ResNet18 fails the other way round under noise**: FAR rises to 0.73 at white
  noise 0 dB – strangers would be let in. Its EER under noise (0.27–0.36) is also much worse than
  ours, so the pretrained network is less robust although it is equally good on clean data.
- Possible remedies (not done here): noise / reverb augmentation during training (P2 has `noise`),
  recording training data in more rooms, or adapting the threshold to the measured noise level.""",

    "SUMMARY": """## Summary

| technique | result |
|---|---|
| #4 optimizers / schedule / weight decay | AdamW + weight decay 1e-2 best on validation (val EER 0.030, test EER 0.042); Adam about equal; SGD worse, lr 1e-2 diverged |
| threshold | validation EER threshold instead of argmax: FAR and FRR closer together |
| #8 MC dropout | uncertainty finds wrong decisions (AUROC up to 0.93); not deciding the 15 % most uncertain clips cuts the error from 10.7 % to 3.2 % |
| #10 transfer learning | fine-tuned ResNet18 ≈ our CNN, frozen clearly worse, ResNet18 from scratch as good → pretraining gives no clear gain |
| noise / reverb | noise → allowed people rejected (FRR ↑); reverb → strangers accepted (FAR ↑) |

**Model for the demo:** `models/p4_adamw_wd1e-2.pt` (`depth_4`, AdamW, weight decay 1e-2), threshold
= validation EER threshold, optionally MC dropout from `mcd_dropout_01` to ask for a repetition when
the model is unsure.""",
}


def build(execute=True):
    nb = nbf.v4.new_notebook()
    for c in cells:
        if c.cell_type == "markdown" and c.source.startswith("{{"):
            key = c.source.strip("{} ")
            c.source = FINDINGS.get(key, f"*({key}: to be written)*")
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if execute:
        NotebookClient(nb, timeout=3600, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT.parent)}}).execute()
    nbf.write(nb, OUT)
    print(f"-> {OUT}")


if __name__ == "__main__":
    build()
