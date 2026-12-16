# Voice Recognition for an Intercom

Introduction to Machine Learning project, academic year 2026/2027.

## The idea

Access to our floor is restricted by a door with a voice-based intercom.
A person speaks into the microphone and the system decides whether to open the door.

This is a **binary classification** task based on the **speaker's voice**:

- the audio is converted to **spectrograms**;
- a **convolutional neural network** (trained from scratch) decides who is allowed in.

## Classes

We classify whether the speaker is one of the **accepted team members**:

| Class | Meaning | Who |
|---|---|---|
| **1** | allowed | Victor, Ulyana, Inigo, Mohammed, Damian, Obama |
| **0** | not allowed | everyone else |

The class depends only on **who is speaking**, not on **what** is said.

File names follow `{class}_{speaker}_{n}`, e.g. `1_Victor_2.wav` or `0_Anna_1.wav`
(see [data_format_spec.md](data_format_spec.md)).

## Repository structure

```
data/
  raw/            original recordings (any format), never modified
  wav/            converted to 16-bit PCM WAV
  metadata.csv    file | class | speaker_id | audio_number
  splits/         train.txt / val.txt / test.txt (recording ids, speaker/session split, in git)
  clips/          3 s clips              (generated, not in git)
  spectrograms/   log-mel .npy + index   (generated, not in git)
  clips_2s/, spectrograms_5s_keepsil/, ...   other preprocessing variants (generated)
src/
  tools/          SoundFileConverter.py (raw → wav), CSVMaker.py (metadata), NoiseAdder.py
  preprocessing/  preprocess.py: wav → clips → spectrograms (+ variants)
                  augment.py: noise, time shift, SpecAugment, mixup
                  experiments.py: experiments #1 and #2
  model/          dataset, split, CNN, metrics, training
                  builder.py, blocks.py: config-driven CNNs (P3)
                  evaluate.py: scores, EER, threshold chosen on validation
                  p4_experiments.py: P4 runner (#4, models for #8, #10, final model)
                  mc_dropout.py (#8), transfer.py (#10, ResNet18), robustness.py (noise / reverb)
configs/
  architecture/   P3 architecture configs (YAML)
  transfer/       pretrained ResNet18: frozen / finetune / scratch
notebooks/
  01_eda.ipynb        exploratory data analysis
  02_training.ipynb   training, learning curves, metrics
  03_eda_dataset.ipynb        EDA of the Milestone 2 dataset
  04_model_exploration.ipynb  model-based exploration (hard samples, embeddings)
  05_training_evaluation.ipynb  optimizers, threshold, MC dropout, transfer learning, final model, noise / reverb
  06_demo.ipynb               interactive intercom demo (microphone)
  build_p2_notebooks.py       regenerates notebooks 03 and 04
  build_p4_notebook.py        builds and executes notebook 05
  build_demo_notebook.py      builds notebook 06
results/          p2_experiments_depth4.csv (#1, #2, final split), p2_experiments.csv (#1, #2, Milestone 2),
                  p3_architectures.csv (P3, final split),
                  p3_architectures_old_split.csv (P3 archive), p4_*.csv (P4)
models/           trained networks (generated, not in git) – except best.pt + best.json (model and thresholds of the demo)
demo_api/         Bunker 7 FastAPI live-predict service
frontend/         Bunker 7 Vite + React UI
```

## Demo

Both entry points use the same decision logic (`src.demo.Intercom`): `models/best.pt` plus thresholds in
`models/best.json` (validation EER). Audio is preprocessed like training; every **3 s** clip is scored with
**30× MC dropout** and the mean p(allowed) yields **ADMIT**, **DENY**, **please repeat** (near the threshold),
or **no speech** (less than ~1 s of voice). On whole test recordings: no allowed person denied, 3 of 89 decided
stranger recordings admitted (FAR 0.034); 12 % of the allowed and 27 % of the strangers are asked to repeat.
On macOS allow microphone access for the terminal / Jupyter / browser.

### Notebook / CLI

```bash
pip install -r requirements.txt
jupyter notebook notebooks/06_demo.ipynb      # run the "Listen" cell and speak for 5 s
python -m src.demo --listen 5                 # the same from the terminal
python -m src.demo path/to/recording.m4a      # decide for an audio file
```

### Live UI (Bunker 7)

Cartoon bunker frontend: tap the mic once and speak for **5 seconds** (it stops by itself) (after silence removal a shorter
take often has less than one 3 s speech clip). **ADMIT** → Earth saved cutscene; **DENY** → Earth doomed;
**REPEAT** / **NO SPEECH** → stay on the mic with a hint (door stays shut).
Details: [`demo_api/README.md`](demo_api/README.md). Override checkpoint with `BUNKER_CHECKPOINT` if needed.

```bash
# terminal 1 — API
source .venv/bin/activate
uvicorn demo_api.main:app --reload --port 8000

# terminal 2 — UI
cd frontend && npm install && npm run dev
```

Open http://127.0.0.1:5173, allow the microphone, then **tap the mic** and speak for 5 s.
Health check: `curl -s http://127.0.0.1:8000/health`.

## How to run

Run all commands from the repository root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.preprocessing.preprocess all   # wav → clips → spectrograms
python -m src.model.train                    # split → training → metrics
```


Preprocessing options (experiments #1 and #2):

```bash
python -m src.preprocessing.preprocess variants     # 1 / 2 / 3 / 5 s, silence removed / kept
python -m src.model.train --clip-sec 2 --norm global --augment noise,specaug --name my_run
python -m src.preprocessing.experiments             # all runs of #1 and #2 -> results/p2_experiments.csv
# final-split re-run on depth_4 (report, section 3) -> results/p2_experiments_depth4.csv
python -m src.preprocessing.experiments --arch configs/architecture/depth_4.yaml \
    --optimizer adamw --weight-decay 1e-2 --prefix p2d4 --out results/p2_experiments_depth4.csv
```

| Option | Values | Default |
|---|---|---|
| `--clip-sec` | 1, 2, 3, 5 | 3 |
| `--keep-silence` | silence kept instead of removed | removed |
| `--norm` | `clip` (per clip), `global`, `global_band` (per mel band), `none` – global stats from the training set only | `clip` |
| `--augment` | `none` or any of `noise,shift,specaug,mixup` (training set only) | `none` |

Training and evaluation (P4, see `notebooks/05_training_evaluation.ipynb`):

```bash
# final model (models/best.pt is in git; this re-trains it from scratch, ~10 min on CPU)
python -m src.model.p4_experiments --group augment --only aug_noise_shift
cp models/p4_aug_noise_shift.pt models/best.pt
python -m src.model.evaluate models/best.pt          # metrics at 0.5 and at the validation EER threshold

python -m src.model.p4_experiments --list            # runs of each group
python -m src.model.p4_experiments --group optim     # #4  -> results/p4_experiments.csv
python -m src.model.p4_experiments --group mcdropout # models with dropout for #8
python -m src.model.p4_experiments --group transfer  # #10 (downloads ResNet18 weights, ~45 MB)
python -m src.model.p4_experiments --group augment   # final model candidates (augmentation)
python -m src.model.mc_dropout models/p4_mcd_dropout_01.pt models/p4_mcd_dropout_025.pt   # -> results/p4_mc_dropout.csv
python -m src.model.robustness models/p4_aug_noise_shift.pt models/p4_adamw_wd1e-2.pt \
       models/p4_resnet18_finetune.pt models/p4_resnet18_scratch.pt                       # -> results/p4_robustness.csv
python notebooks/build_p4_notebook.py                # rebuild + execute notebook 05
```

| Option | Values | Default |
|---|---|---|
| `--optimizer` | `adam`, `adamw`, `sgd` (`--momentum`, default 0.9) | `adam` |
| `--weight-decay` | e.g. `1e-4`, `1e-2` | `0` |
| `--scheduler` | `none`, `step` (×0.1 after 1/3 and 2/3 of the epochs), `cosine`, `plateau` (×0.5 after 3 epochs without val F1 gain) | `none` |

All P4 runs: 30 epochs on CPU, about 5 min for `depth_4` and 30 min for ResNet18 (fine-tuned / scratch).

After adding new recordings to `data/raw/`, first convert them and rebuild the metadata:

```bash
cd src/tools && python SoundFileConverter.py && python CSVMaker.py && cd ../..
```

The notebooks in `notebooks/` are saved with all outputs and can be read without running them.

## Pipeline

| Step | What happens |
|---|---|
| Conversion | any format → 16-bit PCM WAV |
| Clips | mono, resample to **16 kHz**, remove silence (> 30 dB below the peak), peak normalization, cut into **3 s** clips (remainders < 1.5 s are dropped, longer ones padded) |
| Spectrograms | log-mel, **64 mel bands**, window 1024 (64 ms), hop 256 (16 ms) → array **64 × 188** |
| Split | **class 0 by speaker** (strangers in val/test are never seen in training), **class 1 by recording** within each allowed speaker (every allowed person in all parts, different sessions); ≈ 70 / 15 / 15 of the recordings, seed 42, built on `metadata.csv` so it is the same for all preprocessing variants (`src/model/split.py`) |
| Model | config-driven CNN (P3, `configs/architecture`, see `P3_RESULTS.md`); final: `depth_4_dropout_01` (4 conv blocks 16–32–64–128, dropout 0.1, 0.8 M parameters), saved as `models/best.pt`. Baseline of Milestone 1: CNN from the PyTorch CIFAR10 tutorial |
| Training | Adam (lr 0.001), batch 16, 30 epochs, class-weighted cross-entropy, augmentation of the training set with white noise (10–30 dB SNR) and time shift; the epoch with the best validation macro F1 is saved |
| Decision | accept if p(allowed) ≥ threshold; threshold = EER point of the validation set (`src/model/evaluate.py`) |

## Metrics

Measured separately on the train, validation and test sets:

- **FAR** (False Acceptance Ratio): class-0 samples accepted as class 1, divided by the number of class-0 samples
- **FRR** (False Rejection Ratio): class-1 samples rejected as class 0, divided by the number of class-1 samples
- **macro F1**

A false accept (a stranger let in) is the worse error, but FAR and FRR are kept close to each other: with only 89
allowed validation clips a cost-weighted threshold would be unstable. In the demo, borderline cases get "please repeat".

- **EER** (Equal Error Rate): FAR = FRR point of the FAR/FRR-vs-threshold curve; does not depend on a threshold and is used to rank models on validation
- the **decision threshold** is the EER threshold of the validation set, applied unchanged to the test set (`argmax` = fixed 0.5 is reported as well)

## Results (Milestone 2: preprocessing experiments)

938 recordings (117 allowed, 821 not allowed; 6 allowed and 109 not-allowed speakers),
split 658 / 140 / 140 recordings (train / val / test), simple CNN, 30 epochs, seed 42.
Each row changes one option of the baseline (3 s clips, silence removed, per-clip normalization, no augmentation).
Full results with the train part: `results/p2_experiments.csv`.
This table is the Milestone 2 snapshot (previous split). The experiments were re-run on the final split with
`depth_4`: see section 3 of the report and `results/p2_experiments_depth4.csv`.

| Run | Change | val macro F1 | test macro F1 | test FAR | test FRR |
|---|---|---|---|---|---|
| `baseline` | – | 0.784 | 0.807 | 0.116 | 0.207 |
| `aug_noise` | augmentation: noise | 0.791 | 0.776 | 0.106 | 0.319 |
| `aug_shift` | augmentation: time shift | **0.845** | **0.896** | 0.061 | 0.103 |
| `aug_specaug` | augmentation: SpecAugment | 0.800 | 0.768 | 0.099 | 0.353 |
| `aug_mixup` | augmentation: mixup | 0.777 | 0.819 | 0.106 | 0.198 |
| `aug_all` | all four augmentations | 0.832 | 0.813 | 0.106 | 0.216 |
| `silence_kept` | silence not removed | 0.789 | 0.825 | 0.092 | 0.222 |
| `len_1s` | 1 s clips | 0.818 | 0.835 | 0.045 | 0.319 |
| `len_2s` | 2 s clips | 0.785 | 0.813 | 0.109 | 0.212 |
| `len_5s` | 5 s clips | 0.785 | 0.727 | 0.161 | 0.329 |
| `norm_global` | global normalization | 0.780 | 0.778 | 0.125 | 0.267 |
| `norm_global_band` | per-mel-band normalization | 0.761 | 0.812 | 0.051 | 0.362 |
| `norm_none` | no normalization | 0.458 | 0.445 | 0.000 | 1.000 |

- Time shift is the best single option: highest validation F1 and FAR / FRR close to each other.
- Without input normalization the network does not learn and predicts only class 0 (FRR = 1.0).
- FRR is usually higher than FAR: class 1 is ~7 times smaller than class 0.
- Every run reaches train F1 ≈ 1.0, so the model still overfits.

Milestone 1 results (77 recordings, old labels) are kept in `notebooks/02_training.ipynb`.

## Results (P4: training & evaluation)

All P4 runs use the **final split** (965 recordings, data frozen in PR #29), 30 epochs, metrics on the
test set at the validation EER threshold. Details, plots and findings: `notebooks/05_training_evaluation.ipynb`.

| Run | val EER | test EER | test macro F1 | test FAR | test FRR |
|---|---|---|---|---|---|
| **`aug_noise_shift`** – `depth_4` + dropout 0.1, noise + shift augmentation (**final model, `models/best.pt`**) | 0.045 | **0.074** | **0.879** | 0.094 | 0.047 |
| `aug_shift_specaug` – same, shift + SpecAugment | 0.040 | 0.100 | 0.857 | 0.104 | 0.087 |
| `mcd_dropout_01` – same network, no augmentation | 0.066 | 0.081 | 0.830 | 0.149 | 0.040 |
| `adam_cosine` – `depth_4`, Adam + cosine schedule (best of #4) | 0.067 | 0.120 | 0.805 | 0.168 | 0.067 |
| `adam` / `adamw_wd1e-2` – `depth_4`, Adam / AdamW wd 1e-2 | 0.081 / 0.092 | 0.112 / 0.126 | 0.785 / 0.786 | | |
| `sgd_lr1e-3` – SGD, momentum 0.9 | 0.089 | 0.123 | 0.726 | 0.272 | 0.053 |
| `sgd_lr1e-2` – SGD, lr 1e-2 | 0.506 | 0.500 | 0.162 | (diverged) | |
| `resnet18_finetune` – ImageNet-pretrained, all layers (reference, not trained from scratch) | 0.010 | 0.035 | 0.914 | 0.072 | 0.007 |
| `resnet18_scratch` – same network, random init | 0.030 | 0.087 | 0.871 | 0.097 | 0.060 |
| `resnet18_frozen` – pretrained, last layer only | 0.133 | 0.126 | 0.756 | 0.227 | 0.067 |

- **Final split is harder than the earlier one** (plain CNN: test EER ≈ 0.04 → 0.12): the new not-allowed
  speakers are recorded like the allowed ones, so the network can no longer use the recording channel.
- **#4:** Adam variants are within noise; weight decay gives no gain; SGD is worse and with lr 1e-2 the network
  collapsed to a constant output (roadblock, dead ReLUs, see notebook 05).
- **#8 MC dropout:** entropy separates wrong from correct test decisions (AUROC 0.92); asking the 15 % most
  uncertain clips to repeat lowers the test error from 13.8 % to 5.9 %.
- **#10:** pretraining clearly helps on the final split (fine-tuned 0.035 vs. same ResNet18 from scratch 0.087),
  but the task requires a network trained from scratch, so it is a reference only.
- **Final model** (chosen on validation): noise + shift augmentation; errors are on the people with the least
  training audio (test FRR Victor 0.17, Ulyana 0.10, others ≤ 0.07) and on strangers recorded like the allowed
  people (FAR 0.16 vs. 0.03 for the public dataset).
- **Noise and reverberation:** the final model is the most robust to white noise (EER 0.106 at 10 dB vs.
  0.21 for the CNN without augmentation and 0.30–0.38 for ResNet18); reverberation (RT60 ≥ 0.6 s) raises FAR to
  ≈ 0.3 for every model.

## Known limitations

- **Class imbalance:** 121 allowed vs. 844 not-allowed recordings (49 vs. 233 min, ≈ 1 : 5), handled with a class-weighted loss.
- **Uneven allowed speakers:** Damian has 51 recordings, Victor only 8; the final model makes most of its rejection errors on
  the people with the least training audio (Victor, Ulyana), see notebook 05.
- **Channel shortcut (reduced, not gone):** 68 % of the class-0 audio comes from a public dataset (clean read speech).
  The final data adds 75 min of strangers recorded like the allowed people; the model rejects the public-dataset strangers
  almost always (test FAR 0.03) but accepts 16 % of the clips of strangers recorded on phones / in videos.
- **Small validation set:** 89 allowed clips (half of them from one person), so one clip = 1.1 % FRR; the threshold chosen on
  validation transfers imperfectly to test, and differences of 1–2 points between models are within noise.
- **Short recordings:** with 3 s clips, 16 recordings are too short after silence removal and produce no clip.
- **Overfitting:** train F1 ≈ 0.99 against ≈ 0.88 on test; dropout and augmentation reduce the gap but do not close it.
- **Reverberation:** no model saw reverberant speech in training; in a reverberant room (RT60 ≥ 0.6 s) about 30 % of
  strangers' clips are accepted (see P4 results).
- **Single seed:** every P2 / P3 / P4 run was trained once (seed 42); differences of 1–2 points are within noise.
  All of them use the final split (`p2_experiments_depth4.csv`, `p3_architectures.csv`, `p4_*.csv`); only the
  Milestone 2 table above and the error analysis of notebook 04 use the previous split.
