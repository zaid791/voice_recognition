"""Builds notebooks/06_demo.ipynb - the interactive intercom demo (one model: models/best.pt).

    python notebooks/build_demo_notebook.py

All cells are executed except the microphone cell (tag ``skip-execution``),
which the user runs live.
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
OUT = Path(__file__).parent / "06_demo.ipynb"

cells = [
    md("""# 06 · Voice intercom – interactive demo

Press **Run** on the cell *"Listen"* below, speak for a few seconds into the laptop microphone, and the
intercom decides whether to open the door.

| Verdict | Meaning |
|---|---|
| **ADMIT** | the voice belongs to one of the allowed people (Victor, Ulyana, Inigo, Mohammed, Damian, Obama) |
| **DENY** | somebody else |
| **NOT SURE – please repeat** | the score is too close to the threshold; say something again |
| **NO SPEECH** | nothing (or too little) was said |

**How it works** (`src/demo.py`)

1. 5 s are recorded at 16 kHz, mono.
2. The same preprocessing as for the training data: silence removal, peak normalization, 3 s clips,
   log-mel spectrogram 64 × 188, per-clip normalization.
3. **One model**, `models/best.pt` – `depth_4` CNN with dropout 0.1, trained **from scratch** with noise and
   time-shift augmentation (chosen on validation, see notebook 05).
4. Every clip is passed 30× through the network with dropout on (**MC dropout**); p(allowed) is the mean over
   the passes and the clips.
5. Thresholds from `models/best.json`, chosen on the **validation** set: ADMIT if p(allowed) ≥ threshold
   (EER point), but *please repeat* if p is within the band around the threshold that holds the 10 % least
   certain validation clips. **Confidence** = how far p is from the threshold (50 % = on the threshold).

**Requirements:** `pip install -r requirements.txt` (includes `sounddevice`); on macOS allow microphone access
for the terminal / Jupyter when asked. Run from the repository root or from `notebooks/`.

**Tips:** speak normally at 30–50 cm from the laptop for the whole 5 s, in a quiet room (reverberation and
background voices make the model accept strangers more often, see notebook 05)."""),
    code("""import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")  # all paths are relative to the repo root
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import librosa, librosa.display

from src.demo import Intercom, logit

intercom = Intercom()   # loads models/best.pt + models/best.json
print(f"threshold p(allowed) = {intercom.threshold:.3f}   repeat if |logit(p) - logit(thr)| < {intercom.repeat_margin:.2f}")

def show(decision, y=None, sr=16000):
    \"\"\"Big verdict + waveform, spectrogram and p(allowed) per 3 s clip.\"\"\"
    colour = {"ADMIT": "#16a34a", "DENY": "#dc2626", "REPEAT": "#d97706", "NO SPEECH": "#6b7280"}[decision.verdict]
    fig, ax = plt.subplots(1, 3 if y is not None else 1, figsize=(15 if y is not None else 5, 3), squeeze=False)
    ax = ax[0]
    if y is not None:
        ax[0].plot(np.arange(len(y)) / sr, y, lw=0.5, color="#374151"); ax[0].set(title="recording", xlabel="s")
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=y.astype(float), sr=sr, n_mels=64), ref=np.max)
        librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="mel", ax=ax[1]); ax[1].set(title="log-mel spectrogram")
    a = ax[-1]
    if decision.clip_p:
        a.bar(range(1, len(decision.clip_p) + 1), decision.clip_p, color=colour)
    a.axhline(intercom.threshold, ls="--", color="k", lw=1, label="threshold")
    a.set(ylim=(0, 1), title="p(allowed) per 3 s clip", xlabel="clip"); a.legend(fontsize=8)
    fig.suptitle(str(decision).split(chr(10))[0], color=colour, fontsize=15, fontweight="bold", y=1.08)
    plt.show()
    print(decision)"""),

    md("""## Listen

Run this cell, wait for *"speak now"*, and talk for 5 seconds. Run it again for the next person."""),
    code("""decision, y = intercom.listen(seconds=5)
show(decision, y)""", metadata={"tags": ["skip-execution"]}),

    md("""## Classify an audio file

Any audio file works (wav, ogg, mp3, m4a …), e.g. a recording that was not used for training."""),
    code("""path = "data/wav/1_Damian_4.wav"   # test-set recording of an allowed person
y, sr = librosa.load(path, sr=16000, mono=True)
show(intercom.decide(y, sr), y, sr)"""),
    code("""path = "data/wav/0_video3_1.wav"   # test-set recording of a stranger
y, sr = librosa.load(path, sr=16000, mono=True)
show(intercom.decide(y, sr), y, sr)"""),

    md("""## How well does the intercom decide whole recordings?

All **test** recordings (never used for training or for choosing thresholds), decided exactly like in the
live demo. Unlike the clip-level metrics of notebook 05, here one decision is made per recording from all
its 3 s clips."""),
    code("""meta = pd.read_csv("data/metadata.csv", sep="|")
meta["recording"] = meta["file"].map(lambda f: os.path.splitext(os.path.basename(f))[0])
test_ids = set(open("data/splits/test.txt").read().split())
rows = []
for _, r in meta[meta["recording"].isin(test_ids)].iterrows():
    y, sr = librosa.load(r["file"], sr=16000, mono=True)
    d = intercom.decide(y, sr)
    rows.append({"recording": r["recording"], "class": r["class"], "speaker": r["speaker_id"],
                 "verdict": d.verdict, "p_allowed": round(d.p_allowed, 3), "clips": d.n_clips})
res = pd.DataFrame(rows)
pd.crosstab(res["class"].map({0: "stranger (0)", 1: "allowed (1)"}), res["verdict"], margins=True)"""),
    code("""dec = res[res["verdict"].isin(["ADMIT", "DENY"])]
s0, s1 = res[res["class"] == 0], res[res["class"] == 1]
d0, d1 = dec[dec["class"] == 0], dec[dec["class"] == 1]
summary = pd.Series({
    "allowed asked to repeat": (s1["verdict"] == "REPEAT").mean(),
    "strangers asked to repeat": (s0["verdict"] == "REPEAT").mean(),
    "FAR on decided recordings (stranger admitted)": (d0["verdict"] == "ADMIT").mean(),
    "FRR on decided recordings (allowed denied)": (d1["verdict"] == "DENY").mean(),
})
print(summary.round(3).to_string())
res[((res["class"] == 1) & (res["verdict"] == "DENY")) | ((res["class"] == 0) & (res["verdict"] == "ADMIT"))]"""),
    md("{{FINDINGS}}"),
]

FINDINGS = """**Findings (demo, test recordings)**

- Deciding a whole recording from several 3 s clips is much more reliable than one clip: on the test
  recordings no allowed person was denied (FRR 0) and 3 of the 89 decided stranger recordings were admitted
  (FAR 0.034; clip level, notebook 05: FAR 0.09, FRR 0.05).
- The price is the *please repeat* answer: about 1 in 8 recordings of allowed people and about 1 in 4 of
  strangers fall into the band around the threshold. For an intercom this is the safer failure – the
  person simply says something again.
- All three admitted strangers are recordings with **only one clip** (3–4 s of speech) – in the live demo,
  speak for the whole 5 s."""


def build(execute=True):
    nb = nbf.v4.new_notebook()
    for c in cells:
        if c.cell_type == "markdown" and c.source == "{{FINDINGS}}":
            c.source = FINDINGS
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if execute:
        NotebookClient(nb, timeout=1800, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT.parent)}}).execute()
    nbf.write(nb, OUT)
    print(f"-> {OUT}")


if __name__ == "__main__":
    build()
