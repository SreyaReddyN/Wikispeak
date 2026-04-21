# workers/tasks_full.py
# ─────────────────────────────────────────────────────────────
# Celery task for the full pipeline (Path A + Path B).
#
# This file contains ONE task: run_pipeline_task.
# It is the background worker version of the old
# _run_pipeline_sync function that used to live in api/main.py.
#
# The only difference from the sync version:
#   - It is decorated with @celery_app.task
#   - It runs in a separate process (the Celery worker)
#   - The API does not wait for it to finish
#   - It has retry logic built in
#
# When the API calls:
#   run_pipeline_task.delay(job_id, mode, question)
#
# Celery puts a message on the Redis queue and returns
# immediately. This worker picks it up and runs the pipeline
# without the API knowing or caring when it finishes.
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from datetime import datetime
from cache.exact_cache import get_cached, set_cached
from workers.celery_app import celery_app
from config import settings


os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

logger = logging.getLogger(__name__)


@celery_app.task(
    name="workers.tasks_full.run_pipeline_task",

    # Retry up to 3 times if the task raises an exception.
    # Wait 60 seconds between retries (exponential backoff).
    # This handles transient failures like network timeouts
    # when fetching Wikipedia or calling Google TTS.
    max_retries=3,
    default_retry_delay=60,

    # Bind=True gives the task access to itself via 'self'.
    # This is needed to call self.retry() inside the task.
    bind=True,
)
def run_pipeline_task(self, job_id: str, mode: str, question: str = None):
    """
    Background task: run the full WikiSpeak++ pipeline.

    Args:
        job_id:   The UUID of the job to process (already in DB)
        mode:     "both", "full", or "rag"
        question: The user's question (or None for summary mode)

    This task:
      1. Updates job status to PROCESSING
      2. Fetches the Wikipedia article
      3. Runs Path A (full article) if mode is "both" or "full"
      4. Runs Path B (RAG) if mode is "both" or "rag"
      5. Converts both summaries to audio
      6. Saves everything to the database
      7. Updates job status to DONE (or FAILED on error)
    """
    # Import DB components inside the task.
    # This avoids loading SQLAlchemy at import time which can
    # cause issues when Celery first discovers tasks.
    from db.models import (
        SessionLocal, get_job, update_job_status,
        JobStatus
    )

    db = SessionLocal()
    job = None

    try:
        job = get_job(db, job_id)
        if not job:
            logger.error(f"Job {job_id} not found in database")
            return

        # ── Mark as processing ────────────────────────────────
        update_job_status(db, job, JobStatus.PROCESSING)
        logger.info(f"[{job_id[:8]}] Worker picked up job: {job.url}")

        # ── Import pipeline components ────────────────────────
        from pipeline.fetcher import fetch_article, ArticleNotFoundError, FetchError
        from pipeline.chunker import chunk_text
        from pipeline.embedder import embed_chunks
        from pipeline.vector_store import ArticleVectorStore, filter_reference_chunks
        from pipeline.summarizer import summarize
        from workers.tts import text_to_speech

        # ── Step 1: Fetch article ─────────────────────────────
        logger.info(f"[{job_id[:8]}] Fetching article...")
        article = fetch_article(job.url)

        cached = get_cached(job.url, job.question)
        if cached:
            logger.info(f"[{job_id[:8]}] Cache hit — returning stored result")
            job.summary_b = cached.get("summary")
            job.audio_path_b = cached.get("audio_path")
            job.latency_b = 0.0
            job.word_count_b = cached.get("word_count", 0)
            update_job_status(db, job, JobStatus.DONE)
            return

        job.article_title = article.title
        job.word_count = article.word_count
        db.commit()
        logger.info(f"[{job_id[:8]}] Fetched '{article.title}' ({article.word_count} words)")

        safe_title = article.title.replace(" ", "_").lower()

        # ── Step 2: Path A — full article ─────────────────────
        if mode in ("both", "full"):
            logger.info(f"[{job_id[:8]}] Running Path A...")
            result_a = summarize(article.text)
            audio_a = text_to_speech(
                result_a.summary,
                filename=f"{safe_title}_path_a"
            )
            job.summary_a    = result_a.summary
            job.audio_path_a = audio_a.file_path
            job.latency_a    = result_a.latency_seconds
            job.word_count_a = result_a.truncated_word_count
            db.commit()
            logger.info(f"[{job_id[:8]}] Path A done ({result_a.latency_seconds:.1f}s)")

        # ── Step 3: Path B — RAG ──────────────────────────────
        if mode in ("both", "rag"):
            logger.info(f"[{job_id[:8]}] Running Path B (RAG)...")

            chunks   = chunk_text(article.text)
            embedded = embed_chunks(chunks)
            filtered = filter_reference_chunks(embedded)
            store    = ArticleVectorStore(filtered)

            # Relevance check — return "I don't know" if the
            # question is not related to the article
            if question and not store.is_query_relevant(question):
                logger.info(f"[{job_id[:8]}] Irrelevant question detected")
                dont_know = (
                    f"I'm sorry, I don't know the answer to that. "
                    f"The article about {article.title} doesn't seem "
                    f"to contain information related to your question. "
                    f"Try asking something directly about {article.title}."
                )
                audio_b = text_to_speech(
                    dont_know,
                    filename=f"{safe_title}_path_b"
                )
                job.summary_b    = dont_know
                job.audio_path_b = audio_b.file_path
                job.latency_b    = 0.0
                job.word_count_b = len(dont_know.split())
                db.commit()
            else:
                # Use question as query or fall back to summary query
                if question:
                    rag_query = question
                    logger.info(f"[{job_id[:8]}] Q&A mode: '{question}'")
                else:
                    rag_query = (
                        f"Main contributions, life, and "
                        f"significance of {article.title}"
                    )
                    logger.info(f"[{job_id[:8]}] Summary mode")

                retrieved_text = store.retrieve_as_text(
                    rag_query,
                    top_k=settings.rag_top_k
                )
                result_b = summarize(retrieved_text)
                audio_b  = text_to_speech(
                    result_b.summary,
                    filename=f"{safe_title}_path_b"
                )
                job.summary_b    = result_b.summary
                job.audio_path_b = audio_b.file_path
                job.latency_b    = result_b.latency_seconds
                job.word_count_b = result_b.original_word_count
                db.commit()
                logger.info(
                    f"[{job_id[:8]}] Path B done "
                    f"({result_b.latency_seconds:.1f}s)"
                )

        # ── Mark complete ─────────────────────────────────────
        set_cached(job.url, job.question, {
            "summary": job.summary_b,
            "audio_path": job.audio_path_b,
            "word_count": job.word_count_b,
            "article_title": job.article_title,
        })
        update_job_status(db, job, JobStatus.DONE)
        logger.info(f"[{job_id[:8]}] Job complete.")

    except (ArticleNotFoundError, FetchError, ValueError) as e:
        # Known errors — do not retry, just mark as failed
        logger.error(f"[{job_id[:8]}] Pipeline error: {e}")
        if job:
            job.error_message = str(e)
            update_job_status(db, job, JobStatus.FAILED)

    except Exception as e:
        # Unknown error — retry up to max_retries times
        logger.error(
            f"[{job_id[:8]}] Unexpected error: {e}",
            exc_info=True
        )
        if job:
            job.error_message = f"Error (attempt {self.request.retries + 1}): {e}"
            db.commit()

        # self.retry() re-queues this task and raises an
        # exception that stops the current execution.
        # If we have hit max_retries, it marks the job failed.
        try:
            raise self.retry(exc=e)
        except self.MaxRetriesExceededError:
            if job:
                job.error_message = f"Failed after {self.max_retries} retries: {e}"
                update_job_status(db, job, JobStatus.FAILED)

    finally:
        db.close()