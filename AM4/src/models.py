from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Complaint(BaseModel):
    item: str
    issue: str
    category: Literal["temperature", "taste", "quality","cooking", "service", "hygiene", "other"]


class PreFilterDecision(BaseModel):
    keep: bool
    reason: str | None = None


class AnalyzeResponse(BaseModel):
    total_reviews: int
    kept_reviews: int
    ignored_reviews: int
    complaints: list[Complaint]
    debug: dict = Field(default_factory=dict)
    debug: dict = Field(default_factory=dict)
