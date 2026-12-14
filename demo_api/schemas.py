"""Response models for the Bunker 7 demo API."""
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    ok: bool
    model: str
    device: str
    checkpoint: str


class PredictResponse(BaseModel):
    class_: int | None = Field(
        serialization_alias="class",
        validation_alias="class",
        description="0 = intruder, 1 = saviour, null = not decided (repeat / no speech)",
    )
    label: str = Field(description="saviour | intruder | repeat | no_speech")
    verdict: str = Field(description="ADMIT | DENY | REPEAT | NO SPEECH (src/demo.py)")
    confidence: float = Field(description="sigmoid of the distance to the threshold, 0.5 ... 1")
    p_allowed: float = Field(description="mean MC-dropout p(allowed) over passes and clips")
    threshold: float = Field(description="validation-EER threshold (models/best.json)")
    clips: int

    model_config = {"populate_by_name": True}
