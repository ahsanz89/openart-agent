from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    VALIDATING = "VALIDATING"
    PREPARING_IMAGES = "PREPARING_IMAGES"
    GENERATING = "GENERATING"
    QUALITY_CHECK = "QUALITY_CHECK"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    REJECTED_BY_MODERATION = "REJECTED_BY_MODERATION"


TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.REJECTED_BY_MODERATION}


class SubjectLabel(StrEnum):
    PERSON_1 = "person_1"
    PERSON_2 = "person_2"
    CHILD = "child"
    FAMILY_MEMBER = "family_member"
    PET = "pet"
    OTHER = "other"


class GenerationType(StrEnum):
    SINGLE = "single"
    COMPOSITION = "composition"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GenerationRequest(Strict):
    """What to make. Photos are sent alongside, in the same order as `subjects`."""

    type: GenerationType = GenerationType.SINGLE
    style: str
    pose: str | None = None
    background: str = "auto"
    subjects: list[SubjectLabel] = Field(default_factory=list, max_length=8)
    model: str | None = None
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    aspect: Literal["auto", "square", "portrait", "landscape"] = "auto"
    resolution: Literal["draft", "standard", "high"] = "standard"
    # Romantic and wedding compositions require this confirmation from the caller.
    adults_confirmed: bool = False

    @model_validator(mode="after")
    def check(self):
        if self.type is GenerationType.COMPOSITION:
            if not self.pose:
                raise ValueError("A composition needs a pose.")
            if len(self.subjects) < 2:
                raise ValueError("A composition needs at least two labelled subjects.")
        elif self.pose:
            raise ValueError("Poses apply only to compositions.")
        return self


class ImageIssue(BaseModel):
    code: str
    severity: Literal["error", "warning"]
    message: str


class ImageReport(BaseModel):
    index: int
    ok: bool
    width: int | None = None
    height: int | None = None
    issues: list[ImageIssue] = Field(default_factory=list)


def now() -> datetime:
    return datetime.now(UTC)


class Job(BaseModel):
    id: str
    status: JobStatus = JobStatus.QUEUED
    request: GenerationRequest
    owner: str = ""
    idempotency_key: str | None = None
    request_hash: str = ""
    model_id: str | None = None
    model_revision: str | None = None
    seed: int | None = None
    attempts: int = 0
    # Real denoising steps reported by the model. Null when the model reports none.
    step: int | None = None
    total_steps: int | None = None
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime = Field(default_factory=now)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    generation_seconds: float | None = None


class JobView(BaseModel):
    """Public form of a job; leaves out ownership and hashes."""

    id: str
    status: JobStatus
    request: GenerationRequest
    model_id: str | None
    model_revision: str | None
    seed: int | None
    attempts: int
    step: int | None
    total_steps: int | None
    warnings: list[str]
    error_code: str | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    generation_seconds: float | None

    @classmethod
    def of(cls, job: Job) -> "JobView":
        return cls(**job.model_dump(include=set(cls.model_fields)))
