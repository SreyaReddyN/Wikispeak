# api/main.py
# ─────────────────────────────────────────────────────────────
# The FastAPI application — the front door of WikiSpeak++.
#
# What FastAPI does:
#   - Listens for HTTP requests on a port (default 8000)
#   - Routes requests to the right function based on URL + method
#   - Validates request bodies using our Pydantic models
#   - Serialises Python objects back to JSON responses
#   - Auto-generates interactive API docs at /docs
#
# In Phase 2 (right now), the pipeline runs SYNCHRONOUSLY.
# That means when you POST /summarize, the server runs the
# entire 23-second pipeline before responding.
# The API will appear to "hang" for 23 seconds.
#
# This is intentional — we're proving the full flow works
# end-to-end through the API before adding async complexity.
#
# In Phase 3, we move the pipeline into a Celery worker so
# POST /summarize returns instantly with a job_id, and the
# pipeline runs in the background.
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from datetime import datetime
from cache.rate_limiter import is_rate_limited
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from eval.rouge_eval import score_summary
from pipeline.fetcher import fetch_article

from config import settings
from db.models import (
    create_tables,
    get_db,
    create_job,
    get_job,
    update_job_status,
    Job,
    JobStatus,
    SessionLocal,
)
from api.models import (
    SummarizeRequest,
    JobCreatedResponse,
    JobStatusResponse,
    HealthResponse,
    job_to_response,
)

# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-30s  %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logger = logging.getLogger("api.main")


# ── FastAPI app ───────────────────────────────────────────────
# The FastAPI() constructor creates the application.
# title, description, version appear in the auto-generated docs.
app = FastAPI(
    title="WikiSpeak++",
    description=(
        "Turn any Wikipedia article into an audio summary. "
        "Compares full-article summarisation (Path A) vs "
        "RAG-based retrieval summarisation (Path B)."
    ),
    version="1.0.0",
)

# ── CORS middleware ───────────────────────────────────────────
# CORS = Cross-Origin Resource Sharing.
# Without this, a browser-based frontend on port 3000 cannot
# call your API on port 8000 — the browser blocks it.
# allow_origins=["*"] means any frontend can call this API.
# In production you'd restrict this to your frontend's domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup event ─────────────────────────────────────────────
# This function runs once when the server starts.
# We use it to create database tables if they don't exist yet.
@app.on_event("startup")
def on_startup():
    logger.info("Starting WikiSpeak++ API...")
    create_tables()
    logger.info(f"Database ready: {settings.database_url}")
    logger.info(f"Debug mode: {settings.debug}")
    logger.info("API ready. Docs at http://localhost:8000/docs")


# ══════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════

# ── GET /health ───────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)):
    """
    Simple health check endpoint.

    Used by monitoring tools and load balancers to verify
    the server is running and the database is reachable.

    Depends(get_db) is FastAPI dependency injection.
    FastAPI calls get_db() automatically, gets a Session,
    and passes it to this function as 'db'.
    The session is closed automatically when the request ends.
    """
    # Try a cheap DB query to verify connectivity
    try:
        from sqlalchemy import text
        db.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception:
        db_status = "error"

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        database=db_status,
    )


# ── POST /summarize ───────────────────────────────────────────
@app.post("/summarize", response_model=JobCreatedResponse, status_code=202)
def create_summarize_job(
    http_request: Request,
    body: SummarizeRequest,
    db: Session = Depends(get_db),
):
    client_ip = http_request.client.host
    if is_rate_limited(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Max 10 requests per minute.")

    logger.info(f"New job request: {body.url} (mode={body.mode})")

    # Step 1: Check cache BEFORE creating a job or touching Celery
    from cache.exact_cache import get_cached
    cached = get_cached(body.url, body.question)
    if cached:
        logger.info(f"Cache hit — returning instantly for: {body.url}")
        job = create_job(db, body.url, question=body.question)
        job.article_title = cached.get("article_title")
        job.summary_b = cached.get("summary")
        job.audio_path_b = cached.get("audio_path")
        job.latency_b = 0.0
        job.word_count_b = cached.get("word_count", 0)
        update_job_status(db, job, JobStatus.DONE)
        return JobCreatedResponse(
            job_id=job.id,
            status="done",
            message="Returned from cache instantly.",
        )

    # Step 2: Cache miss — create job and queue it
    job = create_job(db, body.url, question=body.question)
    logger.info(f"Job created: {job.id}")

    from workers.tasks_full import run_pipeline_task
    run_pipeline_task.delay(job.id, body.mode, body.question)

    return JobCreatedResponse(
        job_id=job.id,
        status="pending",
        message=f"Job queued. Poll GET /jobs/{job.id} for results.",
    )

# ── GET /jobs/{job_id} ────────────────────────────────────────
@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    db: Session = Depends(get_db),
):
    """
    Get the status and results of a summarisation job.

    Path parameter: job_id (the UUID returned by POST /summarize)

    Returns the full job details including both summaries,
    audio file paths, and comparison metrics once complete.
    """
    job = get_job(db, job_id)

    if job is None:
        # HTTPException automatically returns the right HTTP status code
        # and formats the error as JSON: {"detail": "Job not found: ..."}
        raise HTTPException(
            status_code=404,
            detail=f"Job not found: {job_id}",
        )

    return job_to_response(job)

@app.get("/eval/{job_id}")
def evaluate_job(job_id: str, db: Session = Depends(get_db)):
    """
    Run ROUGE evaluation on a completed job.
    Scores the summary against the retrieved chunks (not the full article),
    giving a more meaningful measure of summary quality.
    """
    job = get_job(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.status != JobStatus.DONE:
        raise HTTPException(status_code=400, detail="Job is not done yet.")
    if not job.summary_b:
        raise HTTPException(status_code=400, detail="No summary to evaluate.")

    # Re-run retrieval to get just the relevant chunks
    from pipeline.fetcher import fetch_article
    from pipeline.chunker import chunk_text
    from pipeline.embedder import embed_chunks
    from pipeline.vector_store import ArticleVectorStore

    article = fetch_article(job.url)
    chunks = chunk_text(article.text)
    embedded = embed_chunks(chunks)
    store = ArticleVectorStore(embedded)
    retrieved = store.retrieve_as_text(job.question, top_k=5)

    scores = score_summary(job.summary_b, retrieved)

    return {
        "job_id": job_id,
        "url": job.url,
        "question": job.question,
        "summary": job.summary_b,
        "rouge_scores": scores,
        "interpretation": {
            "rouge1": "word overlap with retrieved chunks",
            "rouge2": "phrase overlap with retrieved chunks",
            "rougeL": "sentence structure overlap with retrieved chunks",
            "note": "Scores are now vs retrieved chunks, not the full article. Higher is better. 0.3+ is good."
        }
    }

# ── GET /jobs ─────────────────────────────────────────────────
@app.get("/jobs", response_model=list[JobStatusResponse])
def list_jobs(
    limit: int = 10,
    db: Session = Depends(get_db),
):
    """
    List recent jobs, newest first.

    Query parameter: limit (default 10, max sensible value ~100)

    Example: GET /jobs?limit=5
    """
    jobs = (
        db.query(Job)
        .order_by(Job.created_at.desc())
        .limit(limit)
        .all()
    )
    return [job_to_response(job) for job in jobs]


# ══════════════════════════════════════════════════════════════
# PIPELINE RUNNER (synchronous — Phase 2 only)
# In Phase 3 this entire function moves into a Celery task.
# ══════════════════════════════════════════════════════════════

def _run_pipeline_sync(job_id: str, mode: str, question: str = None) -> None:
    """
    Run the full WikiSpeak++ pipeline and save results to DB.

    This is a direct port of run_pipeline.py into a function.
    Same steps, same logic — just writes results to the database
    instead of printing them to the terminal.

    Args:
        job_id: The UUID of the job to process
        mode:   "both", "full", or "rag"
    """
    # We create a fresh DB session here because this function
    # runs in the same thread as the request handler.
    # Using the same session as the request can cause issues.
    db = SessionLocal()

    try:
        job = get_job(db, job_id)
        if not job:
            logger.error(f"Job {job_id} not found in DB")
            return

        # Mark as processing
        update_job_status(db, job, JobStatus.PROCESSING)
        logger.info(f"[{job_id[:8]}] Starting pipeline for: {job.url}")

        # ── Import pipeline components ────────────────────────
        from pipeline.fetcher import fetch_article, ArticleNotFoundError, FetchError
        from pipeline.chunker import chunk_text
        from pipeline.embedder import embed_chunks
        from pipeline.vector_store import ArticleVectorStore, filter_reference_chunks
        from pipeline.summarizer import summarize
        from workers.tts import text_to_speech

        # ── Step 1: Fetch ─────────────────────────────────────
        logger.info(f"[{job_id[:8]}] Fetching article...")
        article = fetch_article(job.url)

        job.article_title = article.title
        job.word_count = article.word_count
        db.commit()
        logger.info(f"[{job_id[:8]}] Fetched '{article.title}' ({article.word_count} words)")

        safe_title = article.title.replace(" ", "_").lower()

        # ── Path A: full article ──────────────────────────────
        if mode in ("both", "full"):
            logger.info(f"[{job_id[:8]}] Running Path A (full article)...")
            result_a = summarize(article.text)
            audio_a = text_to_speech(result_a.summary, filename=f"{safe_title}_path_a")

            job.summary_a = result_a.summary
            job.audio_path_a = audio_a.file_path
            job.latency_a = result_a.latency_seconds
            job.word_count_a = result_a.truncated_word_count
            db.commit()
            logger.info(f"[{job_id[:8]}] Path A done ({result_a.latency_seconds:.1f}s)")

        # ── Steps for Path B: chunk → embed → retrieve ────────
        if mode in ("both", "rag"):
            logger.info(f"[{job_id[:8]}] Running Path B (RAG)...")

            chunks = chunk_text(article.text)
            embedded = embed_chunks(chunks)
            filtered = filter_reference_chunks(embedded)
            store = ArticleVectorStore(filtered)

            
            # If user asked a question, use it directly as the retrieval query.
# If no question, fall back to a generic summarisation query.
            if question:
                rag_query = question
                logger.info(f"[{job_id[:8]}] Q&A mode: '{question}'")
            else:
                rag_query = f"Main contributions, life, and significance of {article.title}"
                logger.info(f"[{job_id[:8]}] Summary mode (no question provided)")
            retrieved_text = store.retrieve_as_text(rag_query, top_k=settings.rag_top_k)

            result_b = summarize(retrieved_text)
            audio_b = text_to_speech(result_b.summary, filename=f"{safe_title}_path_b")

            job.summary_b = result_b.summary
            job.audio_path_b = audio_b.file_path
            job.latency_b = result_b.latency_seconds
            job.word_count_b = result_b.original_word_count
            db.commit()
            logger.info(f"[{job_id[:8]}] Path B done ({result_b.latency_seconds:.1f}s)")

        # ── Mark complete ─────────────────────────────────────
        update_job_status(db, job, JobStatus.DONE)
        logger.info(f"[{job_id[:8]}] Job complete.")

    except (ArticleNotFoundError, FetchError, ValueError) as e:
        logger.error(f"[{job_id[:8]}] Pipeline failed: {e}")
        if job:
            job.error_message = str(e)
            update_job_status(db, job, JobStatus.FAILED)

    except Exception as e:
        logger.error(f"[{job_id[:8]}] Unexpected error: {e}", exc_info=True)
        if job:
            job.error_message = f"Unexpected error: {str(e)}"
            update_job_status(db, job, JobStatus.FAILED)

    finally:
        db.close()