# workers/celery_app.py
# ─────────────────────────────────────────────────────────────
# Creates and configures the Celery application object.
#
# What is Celery?
#   Celery is a task queue library. It lets you define Python
#   functions as "tasks" that can be run in the background by
#   a separate worker process instead of inside your API.
#
# What is Redis doing here?
#   Celery needs two things from Redis:
#
#   1. Broker: where tasks are sent TO.
#      When the API calls task.delay(), Celery puts a message
#      on the Redis broker. The worker reads from this.
#
#   2. Backend: where task RESULTS are stored.
#      After a worker finishes a task, Celery stores the result
#      in the Redis backend so you can check on it later.
#
#   In our case both broker and backend point to the same
#   Redis instance (just different database numbers).
#
# Why a separate file?
#   Every file that defines or calls a Celery task needs to
#   import the same Celery app object. Putting it in one place
#   means there is no duplication and no circular imports.
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

from celery import Celery
from config import settings

# ── Create the Celery app ─────────────────────────────────────
# The first argument is the name of the module — used by Celery
# for naming tasks internally.
celery_app = Celery(
    "wikispeak",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

# ── Configuration ─────────────────────────────────────────────
celery_app.conf.update(
    # Task serialisation format — JSON is human readable and
    # works across different Python versions
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],

    # Timezone
    timezone="UTC",
    enable_utc=True,

    # If a task has been sitting in the queue for more than
    # 10 minutes without being picked up, discard it.
    # This prevents a backlog of stale jobs if the worker
    # was down for a while.
    task_soft_time_limit=600,   # 10 minutes soft limit
    task_time_limit=660,        # 11 minutes hard limit

    # How many tasks a single worker process handles at once.
    # 1 means sequential — safe for CPU-heavy ML tasks like
    # BART inference which can use all available memory.
    # Increase this only if you have multiple GPUs or
    # enough RAM for parallel model inference.
    worker_concurrency=1,

    # Acknowledge the task AFTER it completes, not before.
    # If the worker crashes mid-task, the task goes back
    # to the queue and another worker picks it up.
    task_acks_late=True,

    # Tell workers to only take one task at a time from the
    # queue. Combined with task_acks_late, this ensures
    # no tasks are lost if a worker crashes.
    worker_prefetch_multiplier=1,
)

# ── Auto-discover tasks ───────────────────────────────────────
# Celery looks for tasks in these modules automatically.
# Any function decorated with @celery_app.task in these
# files will be registered and available to workers.
celery_app.autodiscover_tasks([
    "workers.tasks_full",
    "workers.tasks_rag",
])


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Celery app: {celery_app}")
    print(f"Broker:     {settings.celery_broker_url}")
    print(f"Backend:    {settings.celery_result_backend}")
    print(f"Registered tasks: {list(celery_app.tasks.keys())}")