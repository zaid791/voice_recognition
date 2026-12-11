"""Response models for the Bunker 7 demo API."""
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    ok: bool
    model: str
    device: str
    checkpoint: str


class PredictResponse(BaseModel):
    class_: int = Field(
        serialization_alias="class",
        validation_alias="class",
        description="0 = intruder, 1 = saviour",
    )
    label: str
    confidence: float

    model_config = {"populate_by_name": True}
