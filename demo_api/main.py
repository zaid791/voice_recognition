"""Bunker 7 FastAPI app.

Run from the repository root:
    source .venv/bin/activate
    uvicorn demo_api.main:app --reload --port 8000
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from demo_api.predict import DEFAULT_CHECKPOINT, DemoModel
from demo_api.schemas import HealthResponse, PredictResponse

_demo: DemoModel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _demo
    ckpt = Path(os.environ.get("BUNKER_CHECKPOINT", DEFAULT_CHECKPOINT))
    device = os.environ.get("BUNKER_DEVICE", "cpu")
    _demo = DemoModel(checkpoint=ckpt, device=device)
    yield
    _demo = None


app = FastAPI(title="Bunker 7 Demo API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    if _demo is None:
        raise HTTPException(503, "model not loaded")
    return HealthResponse(
        ok=True,
        model=_demo.model_name,
        device=str(_demo.device),
        checkpoint=str(_demo.checkpoint),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(audio: UploadFile = File(...)):
    if _demo is None:
        raise HTTPException(503, "model not loaded")
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty audio upload")
    try:
        result = _demo.predict_bytes(data, audio.filename or "audio.webm")
    except Exception as e:
        raise HTTPException(400, f"could not process audio: {e}") from e
    return PredictResponse.model_validate(
        {
            "class": result["class"],
            "label": result["label"],
            "confidence": result["confidence"],
        }
    )
