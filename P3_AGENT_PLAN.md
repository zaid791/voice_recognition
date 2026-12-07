# P3 Agent Implementation Plan — Architectures

**Owner role:** P3 (architectures)  
**Human learning doc:** `P3_LEARNING_PLAN.md` (concepts)  
**This doc:** short, ordered work packets for AI coding agents  
**Graded techniques:** #3 layers, #5 BN placement, #6 skips, #7 dropout, #9 activation×init  
**Baseline to keep working:** `SimpleCNN` in `src/model/cnn.py` + `python -m src.model.train`

---

## Goal

Ship a **config-driven CNN builder**, wire it into training, run a **thin ablation grid**, and leave **one best checkpoint + CSV** for the demo.

## Non-goals (do not implement)

- Optimizers sweep, MC dropout, transfer learning (other people / later)
- Frontend / mic demo UI
- Rewriting preprocessing or the speaker/session split
- 100+ random architecture searches

## Hard constraints

1. Input shape default: `(1, 64, 188)`; output logits shape `(N, 2)`.
2. Keep `SimpleCNN` importable; do not break existing `train` without `--config`.
3. One change-axis per experiment wave; fixed seed (`SEED` from `src.model.utils`), same data/split/epochs within a wave.
4. Prefer **val macro F1** to rank models; always log test F1 / FAR / FRR.
5. Prefer extending `src/model/train.py` with `--config` over a totally separate trainer (thin wrapper OK if cleaner).

## Suggested default training knobs (unless told otherwise)

| Knob | Value |
|------|-------|
| epochs | 30 (use 2–3 for smoke only) |
| batch | 16 |
| lr | 1e-3 Adam |
| preprocess | default 3 s, silence removed, `norm=clip`, `augment=none` (or team’s best P2 if already agreed) |
| device | CPU for reproducibility unless user asks otherwise |

---

## Dependency graph

```text
T0 smoke baseline
 → T1 config schema + example YAMLs
 → T2 blocks + init + build_model
 → T3 unit/smoke tests for all knobs
 → T4 wire --config into train + results CSV
 → T5 run ablation waves A→E (can be separate agent runs)
 → T6 package: best config, P3_RESULTS.md, demo loader helper
```

Agents should finish **T1–T4** before any long training sweeps.

---

## Work packets

### T0 — Baseline smoke (optional if already green)

**Do**
- Confirm venv + `requirements.txt`.
- Fake forward: `SimpleCNN((1,64,188))` → `(4,2)`.
- If spectrograms missing: `python -m src.preprocessing.preprocess all`.
- Short train: `python -m src.model.train --epochs 2 --name p3_smoke`.

**Done when**
- [ ] Train finishes; checkpoint under `models/`.

---

### T1 — Config schema + starter configs

**Create**
- `configs/architecture/` (directory)
- Schema documented in `configs/architecture/README.md` (10 lines max)

**Fields (required)**

```yaml
name: string
input_shape: [1, 64, 188]
n_classes: 2
n_blocks: int                 # #3
channels: [int, ...]         # len == n_blocks
norm: none | bn_relu | relu_bn   # #5
block_type: plain | residual     # #6
dropout: float                   # #7
activation: relu | sigmoid       # #9
init: xavier | he | uniform      # #9
```

**Add at least these files**
- `baseline_plain.yaml` — closest spirit to current simple net (2 blocks OK)
- `depth_3.yaml`, `depth_4.yaml` — wave A starters
- `bn_relu.yaml`, `relu_bn.yaml`
- `residual.yaml`
- `dropout_025.yaml`, `dropout_05.yaml`
- One act×init example pair (full grid can be generated in T5)

**Done when**
- [ ] Schema listed; ≥6 valid YAML configs exist; names unique.

---

### T2 — Model factory

**Create / edit**
- `src/model/blocks.py` — activation helper, plain block, residual block (1×1 proj when channels change)
- `src/model/init_weights.py` — apply xavier / he / uniform to Conv2d + Linear
- `src/model/builder.py` — `load_config(path) -> dict`, `build_model(cfg) -> nn.Module`
- Keep `src/model/cnn.py` unchanged (baseline)

**Behavior**
- Stack `n_blocks` with given `channels`; pool predictably per block.
- Size classifier head with dummy forward (same idea as `SimpleCNN`).
- Apply `init` after construction.
- Return logits (no softmax).

**Done when**
- [ ] `build_model` works for every schema enum value.
- [ ] Residual + channel change does not crash on `+`.

---

### T3 — Forward smoke tests (no full training)

**Create**
- `tests/test_builder_smoke.py` **or** a small script `scripts/smoke_arch.py`

**For each important combo** (plain/residual × 3 norms × relu/sigmoid × 3 inits × dropout 0/0.25):
- `y = model(torch.randn(2, 1, 64, 188)); assert y.shape == (2, 2)`

**Done when**
- [ ] One command runs the matrix without errors.

---

### T4 — Train wiring + results CSV

**Edit**
- `src/model/train.py` (or `src/model/train_arch.py` + thin CLI)

**Add**
- `--config path/to.yaml` → `build_model(cfg)` instead of `SimpleCNN`
- Save `models/<name>.pt` and append/write `results/p3_architectures.csv`

**CSV columns (minimum)**

```text
run_id, n_blocks, channels, norm, block_type, dropout, activation, init,
best_val_macro_f1, test_macro_f1, test_far, test_frr, epochs, seed
```

**Done when**
- [ ] `python -m src.model.train --config configs/architecture/baseline_plain.yaml --epochs 2` works
- [ ] Without `--config`, old `SimpleCNN` path still works
- [ ] CSV row written

---

### T5 — Ablation waves (separate agent sessions OK)

Run with **full epochs** only after T4. Same seed/data each wave.

| Wave | Technique | Fix | Vary | Runs (approx) |
|------|-----------|-----|------|----------------|
| A | #3 | plain, norm none or fixed, drop 0, relu+he | blocks 2/3/4; two channel patterns | ~6 |
| B | #5 | best-ish depth from A | `none` / `bn_relu` / `relu_bn` | 3 |
| C | #6 | best from B | `plain` vs `residual` | 2 |
| D | #7 | best from C | dropout `0` / `0.25` / `0.5` | 3 |
| E | #9 | best backbone | relu/sigmoid × xavier/he/uniform | ≤6 |

**After each wave:** update CSV; 2–3 sentence note in `results/p3_notes.md`.

**Done when**
- [ ] Every technique #3/#5/#6/#7/#9 has ≥ required comparison values in CSV
- [ ] One `run_id` marked `recommended: true` (column or note)

---

### T6 — Package for demo / teammates

**Create**
- `P3_RESULTS.md` — table summary + how to reproduce (≤15 commands)
- `src/model/load_demo.py` — `load_model_for_demo(checkpoint, config) -> model.eval()`
- Point README “Model” line to P3 builder (short paragraph only)

**Done when**
- [ ] Teammate can train one config and load the winner for demo
- [ ] Best `.pt` + matching YAML path documented

---

## Agent operating rules

1. **One packet per session** when possible (T2, then T3, then T4…).  
2. **Do not** delete or “simplify away” FAR/FRR logging.  
3. **Do not** change split logic in `src/model/split.py`.  
4. If spectrograms are missing, run preprocess or stop and report blocker — do not invent metrics.  
5. Prefer small diffs; match existing code style in `src/model/`.  
6. After code packets (T2–T4), run smoke before starting T5.  
7. Commit message style: short why (“Add config-driven CNN builder for P3 ablations”).

## Verification cheat sheet

```bash
source .venv/bin/activate
python -c "import torch; from src.model.cnn import SimpleCNN; \
 m=SimpleCNN(); y=m(torch.randn(4,1,64,188)); assert y.shape==(4,2)"

# after T2/T3
python scripts/smoke_arch.py   # or: pytest tests/test_builder_smoke.py -q

# after T4
python -m src.model.train --epochs 2 --name p3_legacy_smoke
python -m src.model.train --config configs/architecture/baseline_plain.yaml --epochs 2
```

## Definition of done (P3 for agents)

- [ ] Config → `build_model` covers #3/#5/#6/#7/#9 knobs  
- [ ] Train accepts `--config`; baseline train still works  
- [ ] `results/p3_architectures.csv` has full thin grid  
- [ ] Best config + checkpoint named for demo  
- [ ] `P3_RESULTS.md` explains how to reproduce  

---

*Derived from `P3_LEARNING_PLAN.md`, `README.md` (M2 baseline), and current `src/model/{cnn,train}.py`.*
