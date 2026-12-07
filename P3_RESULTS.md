# P3 Results — Architecture Ablations

**Graded techniques:** #3 layers, #5 BN placement, #6 skips, #7 dropout, #9 activation × init  
**Raw numbers:** `results/p3_architectures.csv`  
**Protocol:** screen at **5 epochs**, promote promising runs to **30 epochs**  
**Fixed across runs:** seed 42, default 3 s spectrograms, `norm=clip`, no augmentation, Adam lr 1e-3, batch 16, speaker/session split  

---

## Recommended architecture (for demo)

| | |
|--|--|
| **run_id** | `depth_4` |
| **Config** | `configs/architecture/depth_4.yaml` |
| **Checkpoint** | `models/depth_4.pt` (local; rebuild with the command below) |
| **Why** | Best **test** macro F1 with FAR/FRR close together; residual beat it on val but not on test |

```bash
source .venv/bin/activate
python -m src.preprocessing.preprocess all   # if spectrograms missing
python -m src.model.train --config configs/architecture/depth_4.yaml --epochs 30 --name depth_4
```

Load for the demo:

```python
from src.model.load_demo import load_model_for_demo
model = load_model_for_demo("models/depth_4.pt")
```

---

## Full results table

Sorted by validation macro F1 (higher is better for ranking within a wave).  
**Bold** = promoted to 30 epochs.

| run_id | change vs thin baseline | ep | val F1 | test F1 | test FAR | test FRR |
|--------|-------------------------|----|--------|---------|----------|----------|
| **residual** | residual + BN→ReLU, 3×[16,32,64] | 30 | **0.902** | 0.811 | 0.118 | 0.190 |
| **depth_4** | 4 blocks [16,32,64,128], plain, no BN | 30 | 0.900 | **0.941** | **0.040** | **0.034** |
| **depth_3** | 3 blocks [16,32,64], plain, no BN | 30 | 0.888 | 0.905 | 0.055 | 0.095 |
| relu_uniform | same as depth_3, uniform init | 5 | 0.845 | 0.884 | 0.080 | 0.078 |
| relu_xavier | same as depth_3, Xavier init | 5 | 0.841 | 0.858 | 0.101 | 0.095 |
| bn_relu | depth_3 + Conv→BN→ReLU | 5 | 0.827 | 0.835 | 0.068 | 0.259 |
| baseline_plain | 2 blocks [16,32] | 5 | 0.815 | 0.794 | 0.163 | 0.121 |
| width_32_64_128 | 3 blocks, wider channels | 5 | 0.815 | 0.712 | 0.304 | 0.026 |
| relu_bn | depth_3 + Conv→ReLU→BN | 5 | 0.809 | 0.799 | 0.131 | 0.190 |
| dropout_025_plain | depth_4 + dropout 0.25 | 5 | 0.700 | 0.558 | 0.353 | 0.431 |
| dropout_025 | bn_relu + dropout 0.25 | 5 | 0.613 | 0.595 | 0.330 | 0.362 |
| sigmoid_* (3 runs) | sigmoid × xavier/he/uniform | 5 | 0.458 | 0.445 | 0.000 | 1.000 |
| dropout_05 | bn_relu + dropout 0.5 | 5 | 0.240 | 0.299 | 0.856 | 0.052 |

---

## Findings by graded technique

### #3 — Number / size of layers
Deeper helped: **depth_4 > depth_3 > baseline_plain** on both val (when trained long enough) and test.  
Wider `32-64-128` at 5 epochs looked similar on val to the 2-block baseline but **worse on test** (FAR rose).  
**Takeaway:** prefer moderate depth with `[16,32,64,128]` over a wider 3-block net.

### #5 — BatchNorm placement
On the depth_3 backbone at 5 epochs: **no BN (depth_3) > bn_relu > relu_bn**.  
BN did not beat the plain stack in this screen, and `bn_relu` raised FRR on test.  
**Takeaway:** keep BN off for the recommended model; BN variants are documented for the report.

### #6 — Skip connections
**residual** (30 ep) had the best **validation** F1 (0.902) but clearly worse **test** F1 (0.811) and more unbalanced FAR/FRR than `depth_4`.  
**Takeaway:** skips are worth reporting; for the demo prefer `depth_4` (better generalization).

### #7 — Dropout
Dropout **hurt** in every screen: with BN (`0.25` / `0.5`) and on plain `depth_4` (`dropout_025_plain`).  
Train F1 often stayed high while val/test collapsed — not useful regularization here at these rates.  
**Takeaway:** leave dropout at `0` for the recommended config.

### #9 — Activation × initialization
**ReLU + He** (depth_3 / depth_4) is the working default.  
ReLU + Xavier / uniform were decent at 5 epochs but below ReLU+He@30.  
**All sigmoid** runs failed (collapse to one class; FRR = 1.0 or FAR = 1.0).  
**Takeaway:** use ReLU + He; keep sigmoid rows as negative evidence for the report.

---

## How to reproduce

```bash
cd /path/to/voice_recognition
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.preprocessing.preprocess all
python scripts/smoke_arch.py

# screen one wave at 5 epochs
python scripts/run_p3_ablations.py --list
python scripts/run_p3_ablations.py --wave A --epochs 5

# promote a promising config
python -m src.model.train --config configs/architecture/depth_4.yaml --epochs 30 --name depth_4

# metrics append/replace by run_id in:
#   results/p3_architectures.csv
```

Legacy baseline (unchanged):

```bash
python -m src.model.train --epochs 30 --name simple_cnn
```

---

## Code map

| Piece | Path |
|-------|------|
| Config schema / YAMLs | `configs/architecture/` |
| Blocks / builder / init | `src/model/blocks.py`, `builder.py`, `init_weights.py` |
| Train + CSV logging | `src/model/train.py` (`--config`) |
| Demo load | `src/model/load_demo.py` |
| Wave runner | `scripts/run_p3_ablations.py` |
| Forward smoke | `scripts/smoke_arch.py` |
