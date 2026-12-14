# Bunker 7 Demo API

Local FastAPI service: mic audio → decision of the intercom for the frontend.
The decision is `src.demo.Intercom` (the same as notebook 06): every 3 s clip × 30 MC-dropout
passes → mean p(allowed) vs. the validation-EER threshold in `models/best.json` →
`ADMIT` / `DENY` / `REPEAT` (close to the threshold) / `NO SPEECH`.

## Setup

From the repository root:

```bash
source .venv/bin/activate
pip install -r requirements.txt

# models/best.pt is in git (final P4 model). Re-train if needed:
# python -m src.model.p4_experiments --group augment --only aug_noise_shift
# cp models/p4_aug_noise_shift.pt models/best.pt
```

Default checkpoint: `models/best.pt`  
Override: `BUNKER_CHECKPOINT=/path/to.pt BUNKER_DEVICE=cpu` (the thresholds in `models/best.json`
were chosen for `models/best.pt`)

## Run

```bash
uvicorn demo_api.main:app --reload --port 8000
```

- Health: `GET http://127.0.0.1:8000/health`
- Predict: `POST http://127.0.0.1:8000/predict` with form field `audio` (file) →
  `{class: 1 | 0 | null, label, verdict, confidence, p_allowed, threshold, clips}`

```bash
curl -s http://127.0.0.1:8000/health
curl -s -F "audio=@data/wav/1_Victor_1.wav" http://127.0.0.1:8000/predict
```
