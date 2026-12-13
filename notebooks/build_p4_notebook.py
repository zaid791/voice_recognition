"""Builds and executes notebooks/05_training_evaluation.ipynb (P4).

The notebook only reads results and trained models, it does not train:
    python -m src.model.p4_experiments --group optim        # technique #4
    python -m src.model.p4_experiments --group mcdropout    # models for #8
    python -m src.model.p4_experiments --group transfer     # technique #10
    python -m src.model.p4_experiments --group augment      # final model (augmentation)
    python -m src.model.mc_dropout models/p4_mcd_dropout_01.pt models/p4_mcd_dropout_025.pt
    python -m src.model.robustness models/p4_aug_noise_shift.pt models/p4_adamw_wd1e-2.pt \
        models/p4_resnet18_finetune.pt models/p4_resnet18_scratch.pt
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
5. **Final model** – best CNN trained with data augmentation; metrics on train / val / test, FRR per person
6. **Test scenarios with noise and reverberation**

All runs use the **final split** (965 recordings, data frozen in PR #29).
Common setup of every run: 3 s clips, silence removed, per-clip normalization, no augmentation (except section 5),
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

    md("""## 5. Final model: CNN + data augmentation

On the final split the plain CNNs of sections 1–3 reach only test EER 0.08–0.13 (see findings of
section 1). The best CNN architecture with dropout 0.1 (`depth_4_dropout_01`) is therefore trained again with
the augmentations of P2 (#1, training set only): `shift` (circular time shift), `shift,specaug`
(+ SpecAugment masks) and `noise,shift` (+ white noise at 10–30 dB SNR). Compared with the same
network without augmentation (`mcd_dropout_01`) and with ResNet18 from scratch.

**Choice of the demo model** (on validation only): the task requires a network trained from scratch, so the
pretrained ResNet18 is not eligible."""),
    code("""cmp = pd.concat([table("augment"), table("mcdropout").loc[["mcd_dropout_01"]],
                 table("transfer").loc[["resnet18_scratch"]]]).sort_values("val EER")
cmp"""),
    code("""FINAL = "aug_noise_shift"   # = models/best.pt, the model of the demo
model_f, ckpt_f = load_checkpoint(f"models/p4_{FINAL}.pt")
ds_f = eval_datasets(ckpt_f)
scores_f = scores_for(model_f, ds_f)
rep_f, thr_f = threshold_report(scores_f)
print(f"final model: {FINAL}   validation EER threshold: {thr_f:.3f}")
rep_f.astype(float).round(3)"""),
    code("""# FRR per allowed person and FAR per source of the strangers, at the validation EER threshold
rows = []
for part in ("val", "test"):
    y, p = scores_f[part]
    clips = ds_f[part].index.reset_index(drop=True).assign(y=y, accepted=(p >= thr_f).astype(int))
    for spk, g in clips[clips["y"] == 1].groupby("speaker_id"):
        rows.append({"part": part, "group": f"allowed: {spk}", "clips": len(g), "error": 1 - g["accepted"].mean()})
    c0 = clips[clips["y"] == 0]
    src = np.where(c0["speaker_id"].astype(str).str.isdigit(), "public dataset", "own recordings / videos")
    for s_, g in c0.groupby(src):
        rows.append({"part": part, "group": f"strangers: {s_}", "clips": len(g), "error": g["accepted"].mean()})
per = pd.DataFrame(rows).pivot(index="group", columns="part", values=["clips", "error"])
per.columns = [f"{p} {m}" for m, p in per.columns]
per[["val clips", "val error", "test clips", "test error"]].round(3)"""),
    md("{{FINAL_FINDINGS}}"),

    md("""## 6. Test scenarios: noise and reverberation

The clean **test** clips are corrupted (white / pink noise, babble of other speakers, echo, synthetic
room reverberation, `src/model/robustness.py`), turned into spectrograms again and classified with the
threshold chosen on the clean validation set. Only the final model (`aug_noise_shift`) saw white
noise during training; none of the models saw reverberation or babble."""),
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

# Findings, written after the experiments (numbers from results/p4_*.csv, final split).
# Validation has 89 allowed / 826 not-allowed clips, so one allowed clip = 1.1 % FRR:
# differences of 1-2 percentage points between runs are within noise.
FINDINGS = {
    "OPTIM_FINDINGS": """**Findings (#4)**

- **On the final split all plain CNNs are clearly weaker than on the earlier split** (val EER
  0.067–0.092, test EER 0.11–0.15; earlier ≈ 0.03–0.05). The final data adds 72 min of not-allowed
  speakers recorded like the allowed ones (phones, voice messages, interviews), so the network can no
  longer separate the classes by recording channel – the task became harder and the numbers more honest.
- **Adam with cosine annealing has the lowest validation EER (0.067**; test EER 0.120, F1 0.805).
  Plain Adam, step and plateau schedules are within 1–2 clips of it. `adam_step` and `adam_plateau`
  are identical: their best epoch (6) comes before the first learning-rate change.
- **Weight decay does not help here**: L2 1e-4 in Adam (val EER 0.082) and AdamW 1e-2 (0.092) are not
  better than plain Adam (0.081).
- **SGD is worse.** With lr 1e-3 it reaches val EER 0.089 but accepts many strangers on test
  (FAR 0.27). With lr 1e-2 training **diverged** again (see roadblock below).
- Train F1 is 0.95–0.99 against val F1 ≈ 0.80–0.85: the network overfits; regularisation through
  dropout and data augmentation (sections 3 and 5) helps more than the optimizer.

**Roadblock: SGD with lr 1e-2 collapsed to a constant output.** After the first epoch the loss stayed
at 0.69 = ln 2 and the network predicted the same class for every clip (val EER 0.5). Suspected
cause: `depth_4` has no batch normalization, so the first large SGD steps (lr 1e-2 with momentum 0.9
→ effective step ~0.1) push most ReLUs into the negative range; they output 0 and get no gradient any
more ("dead ReLUs"), so only the bias of the last layer learns. Adam normalizes the step of every
parameter and does not have this problem; SGD with lr 1e-3 trains normally. The same collapse
happened on both versions of the split.""",

    "THRESHOLD_FINDINGS": """**Findings (threshold)**

- The EER thresholds of the runs vary a lot (0.006 to 0.61): the scores of the networks are **not
  calibrated** probabilities, so a fixed 0.5 is an arbitrary choice.
- The validation EER threshold makes FAR = FRR on validation, but it **does not transfer perfectly to
  test**. For the best run of section 1 it is very low (0.013): half of the allowed validation clips
  come from one person (Ulyana, 45 of 89) whose validation recordings are hard, so the threshold is
  pushed down to accept her – and on test more strangers are accepted (FAR 0.17, FRR 0.07).
  Validation is small; a model whose scores are better separated (section 5) gets a sensible threshold.
- For a door, FAR (a stranger gets in) is arguably worse than FRR (an allowed person repeats the
  phrase). The FAR/FRR curve shows the price: moving the threshold up lowers FAR at the cost of FRR.""",

    "MC_FINDINGS": """**Findings (#8)**

- **Dropout helps on the final split**: `depth_4` with dropout 0.1 has val EER 0.066 / test EER 0.081,
  without dropout (Adam, section 1) 0.081 / 0.112; dropout 0.25 reaches the lowest validation EER of
  all plain CNNs (0.042). With 30 epochs dropout does not hurt (P3 had only 5 epochs and concluded it does).
- **Wrong decisions are much more uncertain.** Predictive entropy separates wrong from correct test
  clips with AUROC 0.92 (dropout 0.1) and 0.91 (dropout 0.25); wrong clips have 3–5× higher entropy.
  Standard deviation and mutual information work similarly.
- **Rejecting uncertain clips** (the intercom asks the speaker to repeat), with the dropout-0.25 model
  (lower MC validation EER): leaving the 15 % most uncertain test clips undecided lowers the error
  from 13.8 % to 5.9 %, 25 % undecided → 3.3 %.
  This is the most effective single measure against errors that we found.
- Averaging 30 passes instead of one deterministic pass does **not** improve the metrics (test EER
  0.081 → 0.093 and 0.113 → 0.124); MC dropout is useful for the uncertainty, not for accuracy.""",

    "TRANSFER_FINDINGS": """**Findings (#10)**

- **On the final split pretraining clearly helps.** The fine-tuned ImageNet ResNet18 is the best
  model of the whole project: val EER 0.010, test EER 0.035, test F1 0.914 (0.943 at argmax),
  FAR 0.072, FRR 0.007. The same network trained from scratch reaches only test EER 0.087, so the gain
  comes from the pretrained weights, not from the bigger network. (On the earlier, easier split the
  three were about equal.)
- **Frozen ImageNet features are clearly worse** (val EER 0.133): filters learned on photos do not
  describe voices without adapting them to spectrograms.
- Cost: ResNet18 has 11.2 M parameters (our `depth_4`: 0.8 M), one epoch takes ~6× longer on CPU.
- The task requires networks **trained from scratch**, so the pretrained ResNet18 is a reference only
  and is not used in the demo; it is also much less robust to noise (section 6).""",

    "FINAL_FINDINGS": """**Findings (final model)**

- **Augmentation with noise and time shift is the best CNN**: val EER 0.045 against 0.066 for the
  same network without augmentation; on test EER 0.074 (vs. 0.081), macro F1 0.879 (0.900 at argmax),
  FAR 0.094, FRR 0.047. Time shift alone does not help (val EER 0.062, test 0.118); shift + SpecAugment
  has the lowest validation EER (0.040) but a worse test EER (0.100).
- **Choice of the demo model** (made on validation only): the three best from-scratch models are
  within 0.030–0.045 val EER, i.e. 1–2 allowed clips. Among them `aug_noise_shift` was chosen because
  an intercom works in noise and it is the only one trained with noise, and it is 14× smaller than
  ResNet18. Section 6 confirms the choice: it is by far the most robust model under white noise.
- Train / val / test: see the table above – the metrics are reported on all three parts as the task
  requires; train macro F1 ≈ 0.99, so there is still a gap to validation / test (≈ 0.88–0.90).
- **Per person** (table above): Damian, Inigo and Mohammed (≈ 7 min of training audio each) are never
  rejected; the errors are on the people with the least training audio – Victor (test FRR 0.17,
  3.7 min in train) and Ulyana (0.10, 3.2 min). More recordings of them would help most.
- **The recording channel still matters**: strangers from the public dataset are almost never accepted
  (test FAR 0.03), strangers recorded like the allowed people (own recordings, voice messages, videos)
  in 16 % of the clips. Nearly all remaining false acceptances come from them – the hard, realistic case.
- Saved as **`models/best.pt`** (copy of `models/p4_aug_noise_shift.pt`) for the demo.""",

    "ROBUST_FINDINGS": """**Findings (noise and reverberation)**

- **Noise augmentation makes the final model by far the most robust to noise**: at white noise
  10 dB its EER is 0.106 (FAR 0.09, FRR 0.15) against 0.214 for the same type of CNN without
  augmentation and 0.30–0.38 for both ResNet18s; at 0 dB 0.186 vs. 0.24–0.47.
- Without augmentation the CNN reacts to noise by **accepting strangers** (FAR 0.20 → 0.28); the
  ResNet18s react by **rejecting allowed people** (FRR 0.01 → 0.56 fine-tuned, 0.06 → 0.63 scratch at
  white 10 dB) – the pretrained network is the best on clean data but the worst under noise.
- **Reverberation makes every model accept strangers**: FAR 0.29–0.34 at RT60 1.0 s for all four
  models. None of them saw reverberation in training; this is the main remaining weakness for a real
  hallway (remedy: reverb augmentation or recordings in more rooms).
- **Babble** (other people talking) is the hardest noise for the final model (FAR 0.22 at 10 dB):
  the noise contains voices, which the model was not trained to ignore. Pink noise at 10 dB raises its
  FRR to 0.50 – augmentation with white noise only partly transfers to other noise colours.""",

    "SUMMARY": """## Summary

| technique | result (final split, test set, threshold = validation EER point) |
|---|---|
| #4 optimizers / schedule / weight decay | Adam variants within noise (best: cosine, val EER 0.067); weight decay no gain; SGD worse, lr 1e-2 diverged (dead ReLUs) |
| threshold | scores not calibrated (EER thresholds 0.006–0.61); validation threshold transfers imperfectly to test |
| #8 MC dropout | dropout helps (val EER 0.081 → 0.066); entropy finds wrong decisions (AUROC 0.92); asking the 15 % most uncertain to repeat cuts the error 13.8 % → 5.9 % |
| #10 transfer learning | fine-tuned ResNet18 best overall (test EER 0.035), clearly better than the same net from scratch (0.087); frozen worst; not allowed for the demo |
| final model | `depth_4` + dropout 0.1 + noise & shift augmentation: test EER 0.074, F1 0.879, FAR 0.094, FRR 0.047 |
| noise / reverb | noise augmentation → most robust model under noise; reverberation still raises FAR to ≈ 0.3 for every model |

**Model for the demo:** `models/best.pt` (= `p4_aug_noise_shift`, `depth_4_dropout_01` trained with
`noise,shift`), threshold = validation EER threshold stored with the results; MC dropout (the model has
dropout 0.1) can be used to ask for a repetition when the model is unsure.""",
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
