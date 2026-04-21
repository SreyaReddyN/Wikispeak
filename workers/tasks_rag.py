# workers/tasks_rag.py
# ─────────────────────────────────────────────────────────────
# Celery task for RAG-only jobs (mode="rag").
#
# Why a separate file?
#   tasks_full.py handles all three modes (both, full, rag).
#   This file exists as a clean entry point for jobs that
#   ONLY need Path B — for example, pure Q&A requests where
#   the user does not need a comparison with Path A.
#
#   In Phase 4, this separation will allow us to route
#   "rag" jobs to a dedicated queue with its own workers,
#   keeping Path A and Path B jobs from competing for
#   the same worker resources.
#
# For now, this simply calls run_pipeline_task with mode="rag"
# so all the actual logic lives in one place.
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from workers.celery_app import celery_app
from workers.tasks_full import run_pipeline_task

logger = logging.getLogger(__name__)


@celery_app.task(
    name="workers.tasks_rag.run_rag_task",
    max_retries=3,
    default_retry_delay=60,
    bind=True,
)
def run_rag_task(self, job_id: str, question: str = None):
    """
    Background task: run only the RAG pipeline (Path B).

    This is a thin wrapper around run_pipeline_task that
    forces mode="rag". Used when the caller only wants
    the retrieval-augmented answer, not the full comparison.

    Args:
        job_id:   The UUID of the job to process
        question: The user's question (or None for summary)
    """
    logger.info(f"[{job_id[:8]}] RAG-only task started")
    # Delegate entirely to the full task with mode="rag"
    # We call it directly (not .delay()) because we are
    # already inside a worker — no need to re-queue.
    run_pipeline_task(self, job_id=job_id, mode="rag", question=question)