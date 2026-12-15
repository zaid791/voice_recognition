# P3 Results — Architecture Ablations

**Graded techniques:** #3 layers, #5 BN placement, #6 skips, #7 dropout, #9 activation × init  
**Raw numbers (final split):** `results/p3_architectures.csv`  
**Previous-split archive:** `results/p3_architectures_old_split.csv`  
**Protocol:** same epoch counts as the original screen (5 epochs, or **30** for promoted runs)  
**Fixed across runs:** seed 42, default 3 s spectrograms, `norm=clip`, no augmentation, Adam lr 1e-3, batch 16, **final** speaker/session split  

Re-run helper: `python scripts/rerun_p3_final_split.py` (refuses to start unless the old CSV backup exists).

---

## Recommended architecture (for demo backbone)

| | |
|--|--|
| **run_id** | `depth_4` |
| **Config** | `configs/architecture/depth_4.yaml` |
| **Checkpoint** | `models/depth_4.pt` (local; rebuild with the command below) |
| **Why** | Best **validation** and **test** macro F1 on the final split; residual is close on val but weaker on test |

```bash
source .venv/bin/activate
python -m src.preprocessing.preprocess all   # if spectrograms missing
python -m src.model.train --config configs/architecture/depth_4.yaml --epochs 30 --name depth_4
```

The shipped live model is still `models/best.pt` (P4: `depth_4` + dropout 0.1 + noise/shift on this same final split).

---

## Full results table (final split)

Sorted by validation macro F1.  
**Bold** = promoted to 30 epochs.

| run_id | change vs thin baseline | ep | val F1 | test F1 | test FAR | test FRR |
|--------|-------------------------|----|--------|---------|----------|----------|
| **depth_4** | 4 blocks [16,32,64,128], plain, no BN | 30 | **0.973** | **0.861** | **0.050** | 0.191 |
| **depth_3** | 3 blocks [16,32,64], plain, no BN | 30 | 0.959 | 0.809 | 0.120 | 0.088 |
| **residual** | residual + BN→ReLU, 3×[16,32,64] | 30 | 0.959 | 0.789 | 0.122 | 0.147 |
| relu_xavier | same as depth_3, Xavier init | 5 | 0.957 | 0.729 | 0.225 | 0.015 |
| bn_relu | depth_3 + Conv→BN→ReLU | 5 | 0.948 | 0.700 | 0.237 | 0.088 |
| relu_uniform | same as depth_3, uniform init | 5 | 0.946 | 0.664 | 0.306 | 0.015 |
| width_32_64_128 | 3 blocks, wider channels | 5 | 0.939 | 0.694 | 0.244 | 0.088 |
| baseline_plain | 2 blocks [16,32] | 5 | 0.929 | 0.781 | 0.134 | 0.132 |
| relu_bn | depth_3 + Conv→ReLU→BN | 5 | 0.894 | 0.641 | 0.289 | 0.162 |
| dropout_025_plain | depth_4 + dropout 0.25 | 5 | 0.829 | 0.594 | 0.285 | 0.353 |
| dropout_025 | bn_relu + dropout 0.25 | 5 | 0.671 | 0.486 | 0.455 | 0.353 |
| dropout_05 | bn_relu + dropout 0.5 | 5 | 0.583 | 0.515 | 0.158 | 0.809 |
| sigmoid_* (3 runs) | sigmoid × xavier/he/uniform | 5 | 0.454 | 0.462 | 0.000 | 1.000 |

Compared with the previous-split archive, absolute scores drop (harder negatives), but the **ranking is unchanged**: `depth_4` remains the best plain CNN.

---

## Findings by graded technique

### #3 — Number / size of layers
Deeper helped: **depth_4 > depth_3 > baseline_plain** on test after 30 epochs.  
Wider `32-64-128` still looks strong on validation at five epochs but weaker on test (FAR 0.24).  
**Takeaway:** keep moderate depth with `[16,32,64,128]`.

### #5 — BatchNorm placement
At five epochs, both BN placements trail the plain stacks that were trained longer; `bn_relu` / `relu_bn` also show higher test FAR than `depth_4`.  
**Takeaway:** BN stays off in the recommended architecture.

### #6 — Skip connections
**residual** matches `depth_3` on validation F1 but loses on test (0.789 vs 0.861 for `depth_4`).  
**Takeaway:** report residuals; deploy the plain `depth_4` backbone.

### #7 — Dropout
Aggressive dropout (0.25 / 0.5) still hurts the five-epoch screens.  
**Takeaway:** P3 recommended config keeps dropout at `0`; P4 later uses mild **0.1** with augmentation on this same final split.

### #9 — Activation × initialization
**ReLU + He** remains the working default.  
Xavier / uniform ReLU screens overfit FAR on the final split.  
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
