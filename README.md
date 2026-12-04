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
notebooks/
  01_eda.ipynb        exploratory data analysis
  02_training.ipynb   training, learning curves, metrics
  03_eda_dataset.ipynb        EDA of the Milestone 2 dataset
  04_model_exploration.ipynb  model-based exploration (hard samples, embeddings)
  build_p2_notebooks.py       regenerates notebooks 03 and 04
results/          p2_experiments.csv (results of experiments #1 and #2)
models/           trained networks (generated, not in git)
```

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
```

| Option | Values | Default |
|---|---|---|
| `--clip-sec` | 1, 2, 3, 5 | 3 |
| `--keep-silence` | silence kept instead of removed | removed |
| `--norm` | `clip` (per clip), `global`, `global_band` (per mel band), `none` – global stats from the training set only | `clip` |
| `--augment` | `none` or any of `noise,shift,specaug,mixup` (training set only) | `none` |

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
| Model | baseline: simple CNN from the PyTorch CIFAR10 tutorial with 1 input channel (to be replaced by the architectures of Milestone 3) |
| Training | Adam (lr 0.001), batch 16, 30 epochs, class-weighted cross-entropy; the epoch with the best validation macro F1 is saved |

## Metrics

Measured separately on the train, validation and test sets:

- **FAR** (False Acceptance Ratio): class-0 samples accepted as class 1, divided by the number of class-0 samples
- **FRR** (False Rejection Ratio): class-1 samples rejected as class 0, divided by the number of class-1 samples
- **macro F1**

FAR and FRR are equally important and should stay close to each other.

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

## Known limitations

- **Class imbalance:** 117 allowed vs. 821 not-allowed recordings (≈ 1 : 7), handled with a class-weighted loss.
- **Uneven allowed speakers:** Damian has 51 recordings, Victor only 7 and Mohammed 8, so FRR should also be checked per speaker.
- **Possible channel shortcut:** ~90 % of class 0 comes from a public dataset (clean read speech), class 1 only from own recordings;
  the model may learn the recording source instead of the voice (checked in `notebooks/04_model_exploration.ipynb`).
- **Short recordings:** with 3 s clips, 16 recordings are too short after silence removal and produce no clip (50 with 5 s clips).
- **Overfitting:** train F1 ≈ 1.0 in every run; regularization and architecture experiments are planned for Milestone 3.
