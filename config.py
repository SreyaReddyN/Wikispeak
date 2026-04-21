# config.py
# ─────────────────────────────────────────────────────────────
# Central settings for WikiSpeak++
# All values are read from environment variables.
# If a .env file exists in the project root, python-dotenv
# loads it automatically before anything else runs.
# ─────────────────────────────────────────────────────────────

from pydantic_settings import BaseSettings  # pip: pydantic-settings
from functools import lru_cache


class Settings(BaseSettings):
    """
    Every attribute here maps 1-to-1 to an environment variable.
    Pydantic reads the variable, validates the type, and raises a
    clear error at startup if something is missing or wrong.

    Precedence (highest → lowest):
      1. Real environment variable  (export FOO=bar)
      2. .env file in project root
      3. Default value defined here
    """

    # ── App ───────────────────────────────────────────────────
    app_name: str = "WikiSpeak++"
    debug: bool = False

    # ── Database ──────────────────────────────────────────────
    # SQLite for now.  Swap to postgres later by changing this one line:
    # postgresql+psycopg2://user:password@localhost:5432/wikispeak
    database_url: str = "sqlite:///./wikispeak.db"

    # ── Redis ─────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    # ── Celery ────────────────────────────────────────────────
    # Celery uses Redis as both the message broker and the result backend.
    # broker  = where tasks are sent  (FastAPI → Redis → Worker)
    # backend = where results are stored after a task finishes
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/0"

    # ── Summarisation model ───────────────────────────────────
    # facebook/bart-large-cnn is the standard pretrained
    # abstractive summarisation model.  It was fine-tuned on
    # CNN/DailyMail news articles — works well on Wikipedia too.
    summarizer_model: str = "facebook/bart-large-cnn"

    # Max tokens BART will accept as input.
    # BART-large-cnn hard limit is 1024.  We set 900 to leave
    # headroom for the decoder.
    summarizer_max_input_tokens: int = 900

    # Output length bounds for the generated summary
    summarizer_min_length: int = 60
    summarizer_max_length: int = 200

    # ── Embeddings (RAG path) ─────────────────────────────────
    # all-MiniLM-L6-v2 is fast, small (80 MB), and good enough
    # for semantic similarity on article chunks.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # How many top-k chunks to retrieve for the RAG summary
    rag_top_k: int = 5

    # ── Chunking ──────────────────────────────────────────────
    # Each chunk = this many sentences
    chunk_size: int = 5
    # Overlap between consecutive chunks (prevents cutting mid-idea)
    chunk_overlap: int = 1

    # ── Cache ─────────────────────────────────────────────────
    # Feature flags — set to False in .env to disable a tier
    cache_exact_enabled: bool = True
    cache_semantic_enabled: bool = True

    # How long exact cache entries live (seconds).  24 hours default.
    cache_ttl_seconds: int = 86400

    # Cosine similarity threshold for semantic cache hit.
    # 0.92 means "very similar" — tune this during experiments.
    semantic_similarity_threshold: float = 0.92

    # ── Rate limiting ─────────────────────────────────────────
    rate_limit_requests: int = 10     # max requests …
    rate_limit_window: str = "1 minute"  # … per this window
    rate_limit_per_minute: int = 10
    # ── Storage ───────────────────────────────────────────────
    # Where generated audio files are saved.
    # In Phase 4 this becomes a GCS bucket path.
    audio_output_dir: str = "outputs/audio"

    # ── TTS ───────────────────────────────────────────────────
    tts_language: str = "en"
    tts_slow: bool = False            # True = slower, clearer speech

    # ── Evaluation ───────────────────────────────────────────
    # Which ROUGE variants to compute when comparing Path A vs B
    rouge_metrics: list[str] = ["rouge1", "rouge2", "rougeL"]

    # ─────────────────────────────────────────────────────────
    # Pydantic config
    # ─────────────────────────────────────────────────────────
    model_config = {
        "env_file": ".env",          # load from .env if present
        "env_file_encoding": "utf-8",
        "case_sensitive": False,     # DATABASE_URL and database_url both work
    }


# ── Singleton pattern ─────────────────────────────────────────
# @lru_cache means this function only runs ONCE for the entire
# lifetime of the process.  Every file that calls get_settings()
# gets back the exact same Settings object — no re-reading .env,
# no re-validating, no extra memory.
@lru_cache
def get_settings() -> Settings:
    return Settings()


# ── Convenience alias ─────────────────────────────────────────
# Other files can do either:
#   from config import settings          (simple)
#   from config import get_settings      (for FastAPI dependency injection)
settings = get_settings()