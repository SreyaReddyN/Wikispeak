# api/models.py
# ─────────────────────────────────────────────────────────────
# Pydantic models for API request and response shapes.
#
# What is Pydantic?
#   Pydantic validates data automatically. If a user sends a
#   request with a missing field or wrong type, Pydantic rejects
#   it with a clear error message before your code even runs.
#
# Two categories of models here:
#
#   Request models  — what the USER sends TO your API
#   Response models — what your API sends BACK to the user
#
# Why separate from db/models.py?
#   The database model (Job) is about storage — it has every
#   field including internal ones like error_message and raw
#   timestamps you might not want to expose publicly.
#
#   The API response model is about the public contract — it
#   shows only what the caller needs, shaped exactly how they
#   need it.
#
#   Keeping them separate means you can change your database
#   schema without breaking your API contract, and vice versa.
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, HttpUrl, field_validator



# ══════════════════════════════════════════════════════════════
# REQUEST MODELS
# These define what a caller must send to your API endpoints.
# ══════════════════════════════════════════════════════════════

class SummarizeRequest(BaseModel):
    url: str
    question: Optional[str] = None   # if None, generates a summary
    mode: str = "both"

    @field_validator("question")
    @classmethod
    def question_must_be_reasonable(cls, v: str) -> str:
        if v and len(v.strip()) < 5:
            raise ValueError("Question must be at least 5 characters")
        if v and len(v) > 500:
            raise ValueError("Question must be under 500 characters")
        return v
    
    @field_validator("url")
    @classmethod
    def url_must_be_wikipedia(cls, v: str) -> str:
    
        """
        Custom validator: ensure the URL is a Wikipedia article URL.

        @validator runs automatically when a SummarizeRequest is created.
        If it raises ValueError, Pydantic turns it into a 422 response.

        cls is the class itself (validators are classmethods).
        v is the value being validated.
        """
        if "wikipedia.org/wiki/" not in v:
            raise ValueError(
                "URL must be a Wikipedia article URL. "
                "Example: https://en.wikipedia.org/wiki/Black_hole"
            )
        return v

    @field_validator("mode")
    @classmethod
    def mode_must_be_valid(cls, v: str) -> str:
        allowed = {"both", "full", "rag"}
        if v not in allowed:
            raise ValueError(f"mode must be one of: {allowed}. Got: '{v}'")
        return v


# ══════════════════════════════════════════════════════════════
# RESPONSE MODELS
# These define what your API sends back to the caller.
# ══════════════════════════════════════════════════════════════

class JobCreatedResponse(BaseModel):
    """
    Response to POST /summarize

    Returned immediately when a job is created.
    The job hasn't run yet — the caller uses job_id to check back.

    Example response:
      {
        "job_id": "874c6a88-e69d-4b18-a294-b9b4af939b8c",
        "status": "pending",
        "message": "Job created. Poll GET /jobs/874c6a88... for results."
      }
    """
    job_id: str
    status: str
    message: str


class SummaryDetail(BaseModel):
    """
    The result from one summarisation path (A or B).
    Nested inside JobStatusResponse below.
    """
    summary: Optional[str] = None
    audio_path: Optional[str] = None
    word_count: Optional[int] = None
    latency_seconds: Optional[float] = None


class ComparisonMetrics(BaseModel):
    """
    Side-by-side metrics comparing Path A and Path B.
    Only present when status is 'done' and mode is 'both'.
    """
    words_seen_a: Optional[int] = None     # words BART read in Path A
    words_seen_b: Optional[int] = None     # words BART read in Path B
    pct_article_a: Optional[float] = None  # % of full article seen
    pct_article_b: Optional[float] = None
    latency_a: Optional[float] = None
    latency_b: Optional[float] = None
    faster_path: Optional[str] = None      # "A" or "B"


class JobStatusResponse(BaseModel):
    """
    Response to GET /jobs/{job_id}

    This is the main response model. Its shape changes depending
    on the job status:

    While pending/processing:
      {
        "job_id": "874c6a88...",
        "status": "pending",
        "url": "https://en.wikipedia.org/wiki/Black_hole",
        "article_title": null,
        "created_at": "2026-03-21T04:32:51",
        "path_a": null,
        "path_b": null,
        "comparison": null,
        "error": null
      }

    When done:
      {
        "job_id": "874c6a88...",
        "status": "done",
        "url": "...",
        "article_title": "Black hole",
        "created_at": "...",
        "completed_at": "...",
        "path_a": {
          "summary": "A black hole is...",
          "audio_path": "outputs/audio/black_hole_path_a.mp3",
          "word_count": 52,
          "latency_seconds": 8.95
        },
        "path_b": { ... },
        "comparison": {
          "words_seen_a": 734,
          "words_seen_b": 566,
          "faster_path": "B"
        },
        "error": null
      }
    """
    job_id: str
    status: str
    url: str
    question: Optional[str] = None
    article_title: Optional[str] = None
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    path_a: Optional[SummaryDetail] = None
    path_b: Optional[SummaryDetail] = None
    comparison: Optional[ComparisonMetrics] = None

    error: Optional[str] = None     # set if status is "failed"

    class Config:
        # This tells Pydantic it's OK to read from SQLAlchemy
        # model objects directly (not just plain dicts).
        # Without this, Pydantic only accepts dict inputs.
        from_attributes = True


class HealthResponse(BaseModel):
    """Response to GET /health — simple server status check."""
    status: str
    app_name: str
    database: str       # "connected" or "error"


# ── Helper: build JobStatusResponse from a Job DB object ─────
# This function converts a SQLAlchemy Job object into a
# JobStatusResponse Pydantic model for the API to return.
#
# This conversion layer is important — it means the API response
# shape is completely independent from the database shape.
# You can add internal DB columns without exposing them in the API.

from db.models import Job  # import here to avoid circular imports


def job_to_response(job: Job) -> JobStatusResponse:
    """Convert a Job database object to a JobStatusResponse."""

    # Build Path A detail if results exist
    path_a = None
    if job.summary_a:
        path_a = SummaryDetail(
            summary=job.summary_a,
            audio_path=job.audio_path_a,
            word_count=int(job.word_count_a) if job.word_count_a else None,
            latency_seconds=job.latency_a,
        )

    # Build Path B detail if results exist
    path_b = None
    if job.summary_b:
        path_b = SummaryDetail(
            summary=job.summary_b,
            audio_path=job.audio_path_b,
            word_count=int(job.word_count_b) if job.word_count_b else None,
            latency_seconds=job.latency_b,
        )

    # Build comparison metrics if both paths completed
    comparison = None
    if path_a and path_b and job.word_count:
        faster = "A" if (job.latency_a or 999) < (job.latency_b or 999) else "B"
        comparison = ComparisonMetrics(
            words_seen_a=int(job.word_count_a) if job.word_count_a else None,
            words_seen_b=int(job.word_count_b) if job.word_count_b else None,
            pct_article_a=round(job.word_count_a / job.word_count * 100, 1) if job.word_count_a else None,
            pct_article_b=round(job.word_count_b / job.word_count * 100, 1) if job.word_count_b else None,
            latency_a=job.latency_a,
            latency_b=job.latency_b,
            faster_path=faster,
        )

    return JobStatusResponse(
        job_id=job.id,
        status=job.status.value if hasattr(job.status, 'value') else job.status,
        url=job.url,
        question=job.question,
        article_title=job.article_title,
        created_at=job.created_at,
        completed_at=job.completed_at,
        path_a=path_a,
        path_b=path_b,
        comparison=comparison,
        error=job.error_message,
    )


# ── Quick manual test ─────────────────────────────────────────
if __name__ == "__main__":
    print("Testing request validation...\n")

    # Valid request
    req = SummarizeRequest(
        url="https://en.wikipedia.org/wiki/Black_hole",
        mode="both"
    )
    print(f"Valid request:")
    print(f"  url:  {req.url}")
    print(f"  mode: {req.mode}")

    # Test invalid URL
    print(f"\nTesting invalid URL...")
    try:
        bad_req = SummarizeRequest(url="https://google.com/not-wikipedia")
    except Exception as e:
        print(f"  Correctly rejected: {e}")

    # Test invalid mode
    print(f"\nTesting invalid mode...")
    try:
        bad_mode = SummarizeRequest(
            url="https://en.wikipedia.org/wiki/Black_hole",
            mode="superfast"
        )
    except Exception as e:
        print(f"  Correctly rejected: {e}")

    # Test response model
    print(f"\nTesting response model...")
    response = JobStatusResponse(
        job_id="874c6a88-test",
        status="pending",
        url="https://en.wikipedia.org/wiki/Black_hole",
    )
    print(f"  Response: {response.model_dump()}")
    print(f"\nAll tests passed.")