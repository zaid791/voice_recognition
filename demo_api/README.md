# Bunker 7 Demo API

Local FastAPI service: mic audio → class 0/1 for the frontend.

## Setup

From the repository root:

```bash
source .venv/bin/activate
pip install -r requirements.txt

# ensure a checkpoint exists (example)
python -m src.model.train --config configs/architecture/depth_4.yaml --epochs 30 --name depth_4
```

Default checkpoint: `models/depth_4.pt`  
Override: `BUNKER_CHECKPOINT=/path/to.pt BUNKER_DEVICE=cpu`

## Run

```bash
uvicorn demo_api.main:app --reload --port 8000
```

- Health: `GET http://127.0.0.1:8000/health`
- Predict: `POST http://127.0.0.1:8000/predict` with form field `audio` (file)

```bash
curl -s http://127.0.0.1:8000/health
curl -s -F "audio=@data/wav/1_Victor_1.wav" http://127.0.0.1:8000/predict
```
