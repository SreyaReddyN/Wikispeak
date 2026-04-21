# db/models.py
# ─────────────────────────────────────────────────────────────
# Defines the database tables using SQLAlchemy ORM.
#
# What is an ORM?
#   ORM = Object Relational Mapper.
#   Instead of writing raw SQL like:
#     INSERT INTO jobs (id, url, status) VALUES (?, ?, ?)
#   You write Python like:
#     job = Job(id="abc", url="https://...", status="pending")
#     session.add(job)
#   SQLAlchemy translates the Python into SQL for you.
#
# Why SQLite first?
#   SQLite stores the entire database in a single file (wikispeak.db).
#   Zero configuration, zero server to run.
#   Perfect for learning and development.
#   When we move to PostgreSQL later, only the connection URL changes.
#   All the model code below stays identical.
#
# Tables we define here:
#   - Job: one row per summarisation request
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uuid
from datetime import datetime
from enum import Enum as PyEnum

from sqlalchemy import (
    create_engine,
    Column,
    String,
    Text,
    Float,
    DateTime,
    Enum,
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from typing import Generator

from config import settings


# ── Base class ────────────────────────────────────────────────
# Every table model inherits from Base.
# SQLAlchemy uses Base to track all the tables we define.
Base = declarative_base()


# ── Job status enum ───────────────────────────────────────────
# An enum limits a column to a fixed set of values.
# This prevents invalid states like status="runing" (typo).
# The database enforces that status is always one of these four.
class JobStatus(str, PyEnum):
    PENDING    = "pending"      # job created, not started yet
    PROCESSING = "processing"   # pipeline is running
    DONE       = "done"         # pipeline finished successfully
    FAILED     = "failed"       # pipeline encountered an error


# ── Job table ─────────────────────────────────────────────────
class Job(Base):
    """
    One row per summarisation request.

    Lifecycle of a job:
      1. User submits URL → row created with status=PENDING
      2. Worker picks it up → status=PROCESSING
      3. Pipeline completes → status=DONE, results filled in
      4. If anything fails → status=FAILED, error_message filled in

    We store BOTH Path A and Path B results in the same row so
    the comparison report can be built from a single DB query.
    """

    __tablename__ = "jobs"

    # ── Identity ──────────────────────────────────────────────
    # UUID is better than auto-increment integer for job IDs because:
    #   - They're globally unique (safe to expose in URLs)
    #   - They don't reveal how many jobs have been processed
    #   - They work across multiple database shards
    # default=lambda: str(uuid.uuid4()) means a new UUID is
    # generated automatically when a Job object is created.
    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    # ── Input ─────────────────────────────────────────────────
    url = Column(String(2048), nullable=False)
    question = Column(Text, nullable=True) 
    article_title = Column(String(512), nullable=True)   # filled after fetch
    word_count = Column(Float, nullable=True)            # filled after fetch

    # ── Status ────────────────────────────────────────────────
    # Enum column — only accepts values defined in JobStatus
    status = Column(
        Enum(JobStatus),
        nullable=False,
        default=JobStatus.PENDING,
    )

    # ── Path A results ────────────────────────────────────────
    # Text() means unlimited length string in SQLAlchemy.
    # String(N) means max N characters — risky for summaries.
    summary_a = Column(Text, nullable=True)
    audio_path_a = Column(String(512), nullable=True)
    latency_a = Column(Float, nullable=True)       # seconds BART took
    word_count_a = Column(Float, nullable=True)    # words in summary

    # ── Path B results ────────────────────────────────────────
    summary_b = Column(Text, nullable=True)
    audio_path_b = Column(String(512), nullable=True)
    latency_b = Column(Float, nullable=True)
    word_count_b = Column(Float, nullable=True)

    # ── Evaluation metrics (filled in Phase 4) ────────────────
    rouge1_a = Column(Float, nullable=True)
    rouge1_b = Column(Float, nullable=True)
    rougeL_a = Column(Float, nullable=True)
    rougeL_b = Column(Float, nullable=True)

    # ── Error handling ────────────────────────────────────────
    error_message = Column(Text, nullable=True)  # set if status=FAILED

    # ── Timestamps ───────────────────────────────────────────
    # default=datetime.utcnow means the value is set automatically
    # when the row is first inserted.
    # onupdate=datetime.utcnow means it updates automatically
    # whenever the row is modified.
    created_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )
    completed_at = Column(DateTime, nullable=True)  # set when status→DONE/FAILED

    def __repr__(self) -> str:
        return f"<Job id={self.id[:8]}... status={self.status} url={self.url[:40]}>"


# ── Database engine ───────────────────────────────────────────
# The engine is the connection to the database.
# create_engine() reads the URL from config — either SQLite or PostgreSQL.
#
# connect_args={"check_same_thread": False} is SQLite-specific.
# SQLite was designed for single-threaded use, but our FastAPI app
# is multi-threaded. This flag tells SQLite to allow connections
# from multiple threads — safe when we use proper session management.
engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False},  # SQLite only
    echo=settings.debug,   # if DEBUG=true, prints every SQL query
)


# ── Session factory ───────────────────────────────────────────
# A session is a unit of work with the database.
# Think of it like a shopping basket:
#   - You add things to the basket (session.add)
#   - Nothing actually happens until checkout (session.commit)
#   - If something goes wrong, you can abandon the basket (session.rollback)
#
# SessionLocal is a factory — calling SessionLocal() creates a new session.
SessionLocal = sessionmaker(
    autocommit=False,   # we control when to commit (safer)
    autoflush=False,    # we control when to flush to DB
    bind=engine,
)


# ── Create all tables ─────────────────────────────────────────
def create_tables() -> None:
    """
    Create all tables defined in this file.

    Base.metadata.create_all() looks at every class that inherits
    from Base and creates the corresponding table in the database
    if it doesn't already exist.

    This is safe to call multiple times — it uses CREATE TABLE IF
    NOT EXISTS under the hood, so existing tables are never dropped.

    We call this once at application startup.
    """
    Base.metadata.create_all(bind=engine)
    print(f"Database tables created at: {settings.database_url}")


# ── Session dependency (for FastAPI) ─────────────────────────
# FastAPI uses dependency injection — you declare what a route
# needs, and FastAPI provides it automatically.
#
# This generator function is used as a dependency in API routes:
#
#   @app.get("/jobs/{job_id}")
#   def get_job(job_id: str, db: Session = Depends(get_db)):
#       job = db.query(Job).filter(Job.id == job_id).first()
#       return job
#
# The 'yield' pattern ensures the session is always closed after
# the request finishes, even if an exception occurs.
# This prevents connection leaks.
def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Helper functions ──────────────────────────────────────────
def create_job(db: Session, url: str, question: str = None) -> Job:
    """Create a new job row and return it."""
    job = Job(
        id=str(uuid.uuid4()),
        url=url,
        question=question,
        status=JobStatus.PENDING,
    )
    db.add(job)
    db.commit()
    db.refresh(job)   # reload from DB to get default values
    return job


def get_job(db: Session, job_id: str) -> Job:
    """Fetch a job by ID. Returns None if not found."""
    return db.query(Job).filter(Job.id == job_id).first()


def update_job_status(db: Session, job: Job, status: JobStatus) -> Job:
    """Update job status and set completed_at if terminal state."""
    job.status = status
    if status in (JobStatus.DONE, JobStatus.FAILED):
        job.completed_at = datetime.utcnow()
    db.commit()
    db.refresh(job)
    return job


# ── Quick manual test ─────────────────────────────────────────
if __name__ == "__main__":
    print("Creating database tables...")
    create_tables()

    print("\nTesting job creation...")
    db = SessionLocal()

    # Create a test job
    job = create_job(db, "https://en.wikipedia.org/wiki/Black_hole")
    print(f"Created: {job}")
    print(f"  ID:         {job.id}")
    print(f"  Status:     {job.status}")
    print(f"  Created at: {job.created_at}")

    # Update status
    update_job_status(db, job, JobStatus.PROCESSING)
    print(f"\nUpdated to PROCESSING: {job.status}")

    # Fetch it back
    fetched = get_job(db, job.id)
    print(f"Fetched from DB: {fetched}")

    # Update to DONE with results
    job.summary_a = "A black hole is a region of spacetime..."
    job.latency_a = 8.95
    job.word_count_a = 52
    update_job_status(db, job, JobStatus.DONE)
    print(f"\nUpdated to DONE: {job.status}")
    print(f"  Summary A:    {job.summary_a[:40]}...")
    print(f"  Completed at: {job.completed_at}")

    db.close()
    print("\nAll tests passed.")
    print(f"Database file created: wikispeak.db")