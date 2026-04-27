"""Shared Pydantic models and dataclasses."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class Patient(BaseModel):
    patient_id: str
    listing_id: str
    listing_date: datetime
    age_at_listing: float
    sex: str
    race_ethnicity: str | None = None
    blood_type: str | None = None
    diagnosis_group: str | None = None


class SurvivalLabel(BaseModel):
    patient_id: str
    event_time: float
    event: int
    label_confidence: str = "high"


class ArtifactMeta(BaseModel):
    name: str
    version: str
    fingerprint: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    stage: str
    row_count: int | None = None
