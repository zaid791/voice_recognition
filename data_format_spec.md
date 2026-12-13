# Data Format Specification

All team members must follow this specification so that the data from different sources is consistent and the pipeline is reproducible.

## 1. File format: WAV (16-bit PCM)

- All audio used for training must be stored as **uncompressed WAV, 16-bit PCM**.
- Compressed formats (MP3, M4A, OPUS) remove parts of the signal and leave artifacts on spectrograms.
- **Why it matters:** if one class is recorded in M4A and the other in WAV, the model may learn to detect the compression instead of the actual class.
- Recording in any format (e.g. M4A on a phone, OPUS voice messages) is fine. Files in `data/raw/` are converted to WAV by `src/tools/SoundFileConverter.py`.

## 2. Channels: mono

- All audio is converted to **mono (1 channel)** during preprocessing.
- Stereo adds no useful information for this task.
- A mono spectrogram is a single-channel image, which keeps the CNN simpler and faster.
- The laptop microphone used in the final demo is effectively mono as well.

## 3. Sample rate: 16 kHz

- All audio is resampled to **16 kHz** during preprocessing (`data/wav/` keeps the original sample rate).
- A 16 kHz sample rate preserves frequencies up to **8 kHz** (Nyquist), which covers almost all relevant speech information.
- 16 kHz is the standard for speech datasets and models (Common Voice, LibriSpeech, Speech Commands).
- Smaller files and spectrograms mean faster training.
- **Why it matters:** if some files are 48 kHz and others 16 kHz, their spectrograms differ in the high-frequency range, and the model can use this difference as a shortcut instead of learning the actual class.

## 4. Clip length: 3 seconds (default)

- Recordings are cut into **3-second clips**, which are the samples the CNN sees.
- **Raw recordings are always kept.** Cutting is done in code, so the clip length can be changed with one parameter (`--clip-sec`).
- Before cutting: silence is removed (passages more than 30 dB below the peak) and the waveform is peak-normalized.
- The last piece of a recording is padded with zeros if it is at least half a clip long, otherwise it is dropped.
- Clip length is one of the graded techniques ("choosing the length of a single excerpt"). 1 / 2 / 3 / 5 s and silence kept vs. removed are compared in experiments #1 and #2 (`src/preprocessing/experiments.py`, results in `results/p2_experiments.csv`).

## 5. File naming

Pattern:

```
{class}_{speaker}_{n}.{ext}
```

Examples:

```
1_Victor_2.opus     (class 1, allowed speaker Victor, 2nd recording)
0_Anna_1.wav        (class 0, not-allowed speaker Anna, 1st recording)
0_unk29_1.opus      (speaker name unknown -> not allowed)
0_video3_1.wav      (audio extracted from a video)
0_1088_3.wav        (public dataset, speaker ID 1088, 3rd recording)
```

After cutting into clips:

```
1_Victor_2_c005.wav    (c005 = clip number 5)
```

| Field | Description | Example values |
|---|---|---|
| `class` | class label | `1` = allowed speaker, `0` = anyone else (not allowed) |
| `speaker` | speaker name or code | `Anna`, `Victor`, `video3`, `unk29`, `1088` |
| `n` | number of the recording of this speaker, starting from 1 | `1`, `2`, `3` |

Allowed speakers (class 1): **Victor, Ulyana, Inigo, Mohammed, Damian, Obama**.

Rules:

- Use only Latin letters, digits and `_`.
- **No `_` inside the speaker name**: the name is the part between the first and the second `_` (`0_Anna_Maria_1` would become speaker `Anna`).
- No spaces and no Polish characters (ą, ł, ś, etc.).
- One person = one speaker name in all files (`Damian`, not `Damian` and `damian`).
- Unknown speakers get a new code (`unk38`, `video14`); never reuse a code for another person.
- Codes such as `unk*` or `video*` are treated as separate speakers in the split. If two files are known to contain the same person, give them the same code.

**Why it matters:** the file name shows where each sample comes from. It also makes it possible to split data by speaker or recording, so that clips from the same recording never end up in both train and test (data leakage).

## 6. Data sources

| Source | Class | Where it is added | Speaker codes |
|---|---|---|---|
| own recordings (phone, voice messages) | 0 and 1 | `data/raw/` → converted to `data/wav/` | names, `unk*` |
| audio extracted from videos (incl. public figures) | 0 and 1 | `data/raw/` → converted to `data/wav/` | names, `video*` |
| public speech dataset | 0 | directly to `data/wav/` (already WAV) | numeric IDs |

Most of class 0 comes from the public dataset (clean read speech), while class 1 consists only of own recordings. This is a possible shortcut for the model (source instead of speaker), see `notebooks/03_eda_dataset.ipynb` and `notebooks/04_model_exploration.ipynb`.

## 7. Metadata

All files must be listed in `data/metadata.csv` (separator `|`):

| file | class | speaker_id | audio_number |
|---|---|---|---|
| `data/wav/0_Anna_1.wav` | `0` | `Anna` | `1` |
| `data/wav/1_Victor_2.wav` | `1` | `Victor` | `2` |

- `speaker_id` is the person only (without the recording number); the split by speaker uses it.
- `audio_number` is the `n` from the file name; one recording file = one session.
- `metadata.csv` is generated by `src/tools/CSVMaker.py` (run it from `src/tools/`) from the file names in `data/wav/`.

`metadata.csv` is the main source of truth. The file name is a backup and a convenience.

After cutting, `data/spectrograms/index.csv` lists every clip: `file | class | speaker_id | recording | clip_idx`.

## 8. Train / validation / test split

Made by `src/model/split.py` on `metadata.csv` (≈ 70 / 15 / 15 of the recordings, seed 42):

- **class 0 – by speaker**: every not-allowed speaker is in exactly one part, so val/test contain only voices the model has never heard (measures FAR on new impostors);
- **class 1 – by recording (session)**: every allowed speaker is in all three parts, but with different recordings (measures FRR on new recordings of known people).
  Exception: the longest class-1 recording of each speaker, if it is longer than 120 s (`LONG_SESSION_SEC`), always goes to train, so one long take cannot leave the model with little of that voice. Only one recording per speaker is pinned; further long takes are split normally, so val/test still get enough of every voice. Long takes are not cut into pieces, because that would put the same session in train and test.

The split is stored in `data/splits/{train,val,test}.txt` (one recording id per line) and committed to git, so the whole team uses the same split. It does not depend on the preprocessing variant. After adding recordings, recreate it with `python -m src.model.split --force` and commit the new files.

## 9. Adding new recordings

1. Name the files according to section 5 and put them into `data/raw/` (or public WAV files into `data/wav/`).
2. Check that the speaker name is not already used for another person and that the file is not a duplicate.
3. Convert and rebuild the metadata:
   ```bash
   cd src/tools && python SoundFileConverter.py && python CSVMaker.py && cd ../..
   ```
4. Recreate the split: `python -m src.model.split --force`.
5. Rebuild clips and spectrograms: `python -m src.preprocessing.preprocess all` (and `variants` if needed).

## 10. Folder structure

```
data/
  raw/           # original recordings, any format, never modified
  wav/           # 16-bit PCM WAV (original sample rate and channels kept)
  metadata.csv   # file | class | speaker_id | audio_number
  splits/        # train.txt / val.txt / test.txt: recording ids per part   (in git)
  clips/         # mono, 16 kHz, silence removed, normalized, 3 s clips    (not in git)
  spectrograms/  # log-mel spectrograms (.npy) + index.csv                 (not in git)
  clips_2s/, spectrograms_2s/, spectrograms_5s_keepsil/, ...
                 # other preprocessing variants (clip length, silence kept) (not in git)
```

Spectrograms: log-mel in dB, 64 mel bands, window 1024 (64 ms), hop 256 (16 ms) → **64 × 188** for a 3 s clip.

Each step can be recomputed from the previous one without overwriting the original data, which keeps the pipeline reproducible.
