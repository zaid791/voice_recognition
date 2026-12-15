# P3 Results — Architecture Ablations

**Graded techniques:** #3 layers, #5 BN placement, #6 skips, #7 dropout, #9 activation × init  
**Raw numbers (final split):** `results/p3_architectures.csv`  
**Previous-split archive:** `results/p3_architectures_old_split.csv`  
**Protocol:** same epoch counts as the original screen (5 epochs, or **30** for promoted runs)  
**Fixed across runs:** seed 42, default 3 s spectrograms, `norm=clip`, no augmentation, Adam lr 1e-3, batch 16, **final** speaker/session split (train/val/test clips **3030 / 915 / 776**; test class counts **626 / 150**)

Re-run helper: `python scripts/rerun_p3_final_split.py` (refuses to start unless the old CSV backup exists).

---

## Recommended architecture (for demo backbone)

| | |
|--|--|
| **run_id** | `depth_4` |
| **Config** | `configs/architecture/depth_4.yaml` |
| **Checkpoint** | `models/depth_4.pt` (local; rebuild with the command below) |
| **Why** | Close second on final-split macro F1; lower test FRR than `depth_3` (0.133 vs 0.220); kept for continuity with the earlier screen and the shipped P4/`best.pt` backbone. Pure screen leader on this seed is `depth_3` (val/test F1 0.882 / 0.860). |

```bash
source .venv/bin/activate
python -m src.preprocessing.preprocess all   # if spectrograms missing
python -m src.model.train --config configs/architecture/depth_4.yaml --epochs 30 --name depth_4
```

The shipped live model is still `models/best.pt` (P4: `depth_4` + dropout 0.1 + noise/shift on this same final split).

---

## Full results table (final split)

Sorted by validation macro F1.  
**Bold** = promoted to 30 epochs. Screen F1 leader among those is `depth_3`.

| run_id | change vs thin baseline | ep | val F1 | test F1 | test FAR | test FRR |
|--------|-------------------------|----|--------|---------|----------|----------|
| width_32_64_128 | 3 blocks, wider channels | 5 | 0.892 | 0.792 | 0.102 | 0.280 |
| **depth_3** | 3 blocks [16,32,64], plain, no BN | 30 | **0.882** | **0.860** | **0.056** | 0.220 |
| **residual** | residual + BN→ReLU, 3×[16,32,64] | 30 | 0.879 | 0.828 | 0.104 | 0.173 |
| **depth_4** | 4 blocks [16,32,64,128], plain, no BN | 30 | 0.874 | 0.849 | 0.096 | **0.133** |
| relu_xavier | same as depth_3, Xavier init | 5 | 0.864 | 0.860 | 0.101 | 0.087 |
| baseline_plain | 2 blocks [16,32] | 5 | 0.861 | 0.831 | 0.115 | 0.133 |
| relu_uniform | same as depth_3, uniform init | 5 | 0.854 | 0.834 | 0.139 | 0.053 |
| relu_bn | depth_3 + Conv→ReLU→BN | 5 | 0.800 | 0.811 | 0.120 | 0.180 |
| bn_relu | depth_3 + Conv→BN→ReLU | 5 | 0.787 | 0.749 | 0.040 | 0.527 |
| dropout_025_plain | depth_4 + dropout 0.25 | 5 | 0.647 | 0.632 | 0.380 | 0.113 |
| dropout_025 | bn_relu + dropout 0.25 | 5 | 0.636 | 0.631 | 0.149 | 0.587 |
| dropout_05 | bn_relu + dropout 0.5 | 5 | 0.559 | 0.554 | 0.281 | 0.567 |
| sigmoid_* (3 runs) | sigmoid × xavier/he/uniform | 5 | 0.474 | 0.447 | 0.000 | 1.000 |

Compared with the previous-split archive, absolute scores drop (harder negatives). On this rebuilt final spectrogram set, **`depth_3` edges `depth_4` on macro F1**; `depth_4` still wins on test FRR and remains the demo/P4 backbone.

---

## Findings by graded technique

### #3 — Number / size of layers
After 30 epochs: **depth_3 (0.860) > depth_4 (0.849) > baseline_plain (0.831)** on test F1.  
Wider `32-64-128` tops the five-epoch val screen but weaker on test (FRR 0.28).  
**Takeaway:** keep moderate depth; deploy `[16,32,64,128]` as the P4 backbone (`depth_4`).

### #5 — BatchNorm placement
At five epochs, both BN placements trail the plain 30-epoch stacks; `bn_relu` spikes test FRR (0.527).  
**Takeaway:** BN stays off in the recommended architecture.

### #6 — Skip connections
**residual** is close to `depth_3` on validation F1 but loses on test (0.828 vs 0.860 / 0.849).  
**Takeaway:** report residuals; deploy the plain backbone.

### #7 — Dropout
Aggressive dropout (0.25 / 0.5) still hurts the five-epoch screens.  
**Takeaway:** P3 recommended config keeps dropout at `0`; P4 later uses mild **0.1** with augmentation on this same final split.

### #9 — Activation × initialization
**ReLU + He** remains the working default.  
Xavier is competitive in the five-epoch screen (test F1 0.860) but was not promoted over the longer plain runs.  
**All sigmoid** runs still collapse (FRR = 1.0).

---

## How to reproduce

```bash
cd /path/to/voice_recognition
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.preprocessing.preprocess all

# full re-run on the current split (keeps results/p3_architectures_old_split.csv)
cp results/p3_architectures.csv results/p3_architectures_old_split.csv   # only if re-archiving
python scripts/rerun_p3_final_split.py

# or one wave / one config
python scripts/run_p3_ablations.py --wave A --epochs 5
python -m src.model.train --config configs/architecture/depth_4.yaml --epochs 30 --name depth_4
```

---

## Code map

| Piece | Path |
|-------|------|
| Config schema / YAMLs | `configs/architecture/` |
| Blocks / builder / init | `src/model/blocks.py`, `builder.py`, `init_weights.py` |
| Train + CSV logging | `src/model/train.py` (`--config`) |
| Final-split re-run | `scripts/rerun_p3_final_split.py` |
| Wave runner | `scripts/run_p3_ablations.py` |
| Forward smoke | `scripts/smoke_arch.py` |
