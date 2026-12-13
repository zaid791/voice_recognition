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
                  p4_experiments.py: P4 runner (#4, models for #8, #10)
                  mc_dropout.py (#8), transfer.py (#10, ResNet18), robustness.py (noise / reverb)
configs/
  architecture/   P3 architecture configs (YAML)
  transfer/       pretrained ResNet18: frozen / finetune / scratch
notebooks/
  01_eda.ipynb        exploratory data analysis
  02_training.ipynb   training, learning curves, metrics
  03_eda_dataset.ipynb        EDA of the Milestone 2 dataset
  04_model_exploration.ipynb  model-based exploration (hard samples, embeddings)
  05_training_evaluation.ipynb  optimizers, threshold, MC dropout, transfer learning, noise / reverb
  build_p2_notebooks.py       regenerates notebooks 03 and 04
  build_p4_notebook.py        builds and executes notebook 05
results/          p2_experiments.csv (#1, #2), p3_architectures.csv (P3),
                  p4_experiments.csv, p4_mc_dropout.csv, p4_robustness.csv (P4)
models/           trained networks (generated, not in git)
demo_api/         Bunker 7 FastAPI live-predict service
frontend/         Bunker 7 Vite + React UI
```

## How to run

Run all commands from the repository root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.preprocessing.preprocess all   # wav → clips → spectrograms
python -m src.model.train                    # split → training → metrics
```

### Live demo (Bunker 7)

Cartoon bunker UI: hold the mic for a **full 3 seconds** while speaking.
Teammate voice (class 1) → Earth saved cutscene; anyone else → Earth doomed.
Details: [`demo_api/README.md`](demo_api/README.md).

Requires a trained checkpoint at `models/depth_4.pt` (or set `BUNKER_CHECKPOINT`).

```bash
# terminal 1 — API
source .venv/bin/activate
uvicorn demo_api.main:app --reload --port 8000

# terminal 2 — UI
cd frontend && npm install && npm run dev
```

Open http://127.0.0.1:5173, allow the microphone, then **press and hold** the button for 3s.
Health check: `curl -s http://127.0.0.1:8000/health`.

Preprocessing options (experiments #1 and #2):

```bash
python -m src.preprocessing.preprocess variants     # 1 / 2 / 3 / 5 s, silence removed / kept
python -m src.model.train --clip-sec 2 --norm global --augment noise,specaug --name my_run
python -m src.preprocessing.experiments             # all runs of #1 and #2 -> results/p2_experiments.csv
```

| Option | Values | Default |
|---|---|---|
| `--clip-sec` | 1, 2, 3, 5 | 3 |
| `--keep-silence` | silence kept instead of removed | removed |
| `--norm` | `clip` (per clip), `global`, `global_band` (per mel band), `none` – global stats from the training set only | `clip` |
| `--augment` | `none` or any of `noise,shift,specaug,mixup` (training set only) | `none` |

Training and evaluation (P4, see `notebooks/05_training_evaluation.ipynb`):

```bash
python -m src.model.train --config configs/architecture/depth_4.yaml \
       --optimizer adamw --weight-decay 1e-2 --scheduler none --name best
python -m src.model.evaluate models/best.pt          # metrics at 0.5 and at the validation EER threshold

python -m src.model.p4_experiments --list            # runs of each group
python -m src.model.p4_experiments --group optim     # #4  -> results/p4_experiments.csv
python -m src.model.p4_experiments --group mcdropout # models with dropout for #8
python -m src.model.p4_experiments --group transfer  # #10 (downloads ResNet18 weights, ~45 MB)
python -m src.model.mc_dropout models/p4_mcd_dropout_01.pt     # -> results/p4_mc_dropout.csv
python -m src.model.robustness models/p4_adamw_wd1e-2.pt       # -> results/p4_robustness.csv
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
| Model | config-driven CNN (P3, `configs/architecture`, see `P3_RESULTS.md`); best: `depth_4` (4 conv blocks 16–32–64–128, 0.8 M parameters). Baseline of Milestone 1: CNN from the PyTorch CIFAR10 tutorial |
| Training | AdamW (lr 0.001, weight decay 0.01), batch 16, 30 epochs, class-weighted cross-entropy; the epoch with the best validation macro F1 is saved |
| Decision | accept if p(allowed) ≥ threshold; threshold = EER point of the validation set (`src/model/evaluate.py`) |

## Metrics

Measured separately on the train, validation and test sets:

- **FAR** (False Acceptance Ratio): class-0 samples accepted as class 1, divided by the number of class-0 samples
- **FRR** (False Rejection Ratio): class-1 samples rejected as class 0, divided by the number of class-1 samples
- **macro F1**

FAR and FRR are equally important and should stay close to each other.

- **EER** (Equal Error Rate): FAR = FRR point of the FAR/FRR-vs-threshold curve; does not depend on a threshold and is used to rank models on validation
- the **decision threshold** is the EER threshold of the validation set, applied unchanged to the test set (`argmax` = fixed 0.5 is reported as well)

## Results (Milestone 2: preprocessing experiments)

938 recordings (117 allowed, 821 not allowed; 6 allowed and 109 not-allowed speakers),
split 658 / 140 / 140 recordings (train / val / test), simple CNN, 30 epochs, seed 42.
Each row changes one option of the baseline (3 s clips, silence removed, per-clip normalization, no augmentation).
Full results with the train part: `results/p2_experiments.csv`.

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

Architecture `depth_4`, 30 epochs per run, metrics on the test set at the validation EER threshold.
Details, plots and findings: `notebooks/05_training_evaluation.ipynb`.

| Run | val EER | test EER | test macro F1 | test FAR | test FRR |
|---|---|---|---|---|---|
| `adamw_wd1e-2` – AdamW, weight decay 1e-2 (**best**) | **0.030** | 0.042 | 0.945 | 0.027 | 0.069 |
| `adam` – Adam, lr 1e-3 (reference) | 0.044 | 0.037 | 0.962 | 0.015 | 0.060 |
| `adam_step` / `adam_plateau` / `adam_cosine` | 0.045 / 0.045 / 0.055 | 0.051 / 0.052 / 0.060 | 0.947 / 0.933 / 0.921 | | |
| `sgd_lr1e-3` – SGD, momentum 0.9 | 0.086 | 0.120 | 0.857 | 0.076 | 0.172 |
| `sgd_lr1e-2` – SGD, lr 1e-2 | 0.499 | 0.500 | 0.165 | 1.000 | 0.000 (diverged) |
| `resnet18_finetune` – pretrained, all layers | 0.037 | 0.034 | 0.902 | 0.087 | 0.000 |
| `resnet18_scratch` – same network, random init | 0.020 | 0.063 | 0.908 | 0.066 | 0.052 |
| `resnet18_frozen` – pretrained, last layer only | 0.059 | 0.155 | 0.789 | 0.146 | 0.181 |

- **#4:** AdamW and Adam are about equal; schedules change little; SGD is worse and with lr 1e-2 the network collapsed to a constant output (roadblock, see notebook 05).
- **#10:** pretraining gives no clear gain – fine-tuned ResNet18 ≈ ResNet18 from scratch ≈ our CNN (14× fewer parameters); frozen ImageNet features are clearly worse.
- **#8 MC dropout** (`depth_4`, dropout 0.1, 30 passes): entropy separates wrong from correct test decisions with AUROC 0.93; not deciding the 15 % most uncertain clips lowers the test error from 10.7 % to 3.2 %.
- **Noise and reverberation** (`adamw_wd1e-2`): noise makes the model reject allowed people (FRR 0.07 → 0.72 at white noise 10 dB); reverberation makes it accept strangers (FAR 0.03 → 0.31 at RT60 1 s).

## Known limitations

- **Class imbalance:** 117 allowed vs. 821 not-allowed recordings (≈ 1 : 7), handled with a class-weighted loss.
- **Uneven allowed speakers:** Damian has 51 recordings, Victor only 7 and Mohammed 8, so FRR should also be checked per speaker.
- **Possible channel shortcut:** ~90 % of class 0 comes from a public dataset (clean read speech), class 1 only from own recordings;
  the model may learn the recording source instead of the voice (checked in `notebooks/04_model_exploration.ipynb`).
- **Short recordings:** with 3 s clips, 16 recordings are too short after silence removal and produce no clip (50 with 5 s clips).
- **Overfitting:** train F1 ≈ 1.0 in almost every run; weight decay and dropout help only a little.
- **Not robust to noise / reverberation:** the model was trained on clean recordings only (see P4 results).
