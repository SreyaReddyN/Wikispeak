# pipeline/summarizer.py
# ─────────────────────────────────────────────────────────────
# Wraps the HuggingFace BART model for abstractive summarisation.
#
# "Abstractive" means the model writes new sentences — it doesn't
# just copy the most important sentences from the original text
# (that would be "extractive").  BART reads the article and
# generates a fresh summary in its own words, like a human would.
#
# Key concept — why we need a wrapper at all:
#   The raw HuggingFace pipeline() call works, but it has no
#   awareness of token limits, logging, timing, or error handling.
#   This module adds all of that in one place so every other file
#   just calls summarize(text) and gets back a string.
# ─────────────────────────────────────────────────────────────

import sys
import os
# Ensure project root is on the path so 'config' is always findable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import time
import logging
from dataclasses import dataclass
from typing import Optional

from transformers import pipeline, Pipeline

from config import settings

logger = logging.getLogger(__name__)


# ── Return type ───────────────────────────────────────────────
# We define this BEFORE it's used in function signatures below.
# Same pattern as FetchedArticle in fetcher.py:
# return a dataclass so callers get structured, named data.

@dataclass
class SummaryResult:
    summary: str                  # the generated summary text
    original_word_count: int      # words in the input
    truncated_word_count: int     # words after token truncation
    latency_seconds: float        # how long the model took
    model_name: str               # which model produced this


# ── Model loader (singleton) ──────────────────────────────────
# Loading a model takes 5–15 seconds and uses ~1.5 GB of RAM.
# We never want to load it more than once per process.
#
# _model is a module-level variable (effectively a singleton).
# It starts as None and gets populated on first use.
# Every subsequent call to _get_model() returns the same object.
#
# Optional[Pipeline] is the Python 3.9-compatible way to write
# "this variable is either a Pipeline or None".
# Python 3.10+ allows the shorthand:  Pipeline | None
# We use Optional[] to stay compatible with 3.9.

_model: Optional[Pipeline] = None


def _get_model() -> Pipeline:
    """
    Load the BART summarisation model on first call, then cache it.

    HuggingFace pipeline() handles:
      - Downloading the model weights (~1.6 GB, cached after first run)
      - Tokenisation (text → token IDs)
      - Running the transformer forward pass
      - Decoding (token IDs → text)

    We use task="summarization" which tells HuggingFace we want
    a seq2seq model (encoder-decoder), not a text-generation model.
    """
    global _model

    if _model is None:
        logger.info(f"Loading summarisation model: {settings.summarizer_model}")
        logger.info("This takes 10–30 seconds on first run (downloading weights)...")

        start = time.time()
        _model = pipeline(
            task="summarization",
            model=settings.summarizer_model,

            # device=-1 means CPU.
            # Change to device=0 if you have a CUDA GPU.
            # On Apple Silicon Macs you can use device="mps" for
            # Metal GPU acceleration — but CPU is fine for learning.
            device=-1,
        )
        elapsed = time.time() - start
        logger.info(f"Model loaded in {elapsed:.1f}s")

    return _model


# ── Token truncation ──────────────────────────────────────────
def _truncate_to_token_limit(text: str, model_pipeline: Pipeline) -> str:
    """
    BART has a hard input limit of 1024 tokens.
    A "token" is roughly 0.75 words — not the same as a word.

    If we feed it more than the limit, HuggingFace either silently
    truncates (losing content) or raises an error depending on the
    version.  We handle it explicitly so we always know what happens.

    This function:
      1. Tokenises the text  (text → list of token IDs)
      2. Truncates to our configured limit  (default: 900 tokens)
      3. Decodes back to text  (token IDs → truncated text)

    Why 900 instead of 1024?
      The decoder also uses tokens.  If input fills all 1024 slots,
      there's no room left for generation.  900 input tokens leaves
      124 tokens for the summary — comfortable headroom.
    """
    tokenizer = model_pipeline.tokenizer
    limit = settings.summarizer_max_input_tokens

    # Tokenise without adding special tokens yet (we just want the count)
    tokens = tokenizer.encode(text, truncation=False, add_special_tokens=False)

    if len(tokens) <= limit:
        return text   # already fits — no truncation needed

    logger.debug(f"Truncating {len(tokens)} tokens → {limit}")

    # Truncate the token list, then decode back to a string
    truncated_tokens = tokens[:limit]
    truncated_text = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
    return truncated_text


# ── Main public function ──────────────────────────────────────
def summarize(text: str) -> SummaryResult:
    """
    Summarise a piece of text using BART.

    Args:
        text: The cleaned article text from fetcher.py

    Returns:
        SummaryResult with the summary string and timing metadata

    This is Path A in our two-path comparison:
      Full article (truncated to token limit) → BART → summary
    """
    if not text or not text.strip():
        raise ValueError("Cannot summarise empty text")

    model = _get_model()

    # Step 1: truncate to model's token limit
    truncated = _truncate_to_token_limit(text, model)
    original_words = len(text.split())
    truncated_words = len(truncated.split())

    if truncated_words < original_words:
        logger.info(
            f"Text truncated: {original_words} → {truncated_words} words "
            f"(model limit: {settings.summarizer_max_input_tokens} tokens)"
        )

    # Step 2: run the model
    logger.info("Running BART summarisation...")
    start = time.time()

    # The pipeline returns a list of dicts, even for a single input.
    # result[0]["summary_text"] is the actual summary string.
    result = model(
        truncated,
        min_length=settings.summarizer_min_length,
        max_length=settings.summarizer_max_length,

        # do_sample=False means greedy / beam search decoding.
        # The output is deterministic — same input always gives
        # same output.  Good for caching and reproducibility.
        do_sample=False,
    )

    elapsed = time.time() - start
    summary_text = result[0]["summary_text"]

    logger.info(f"Summarisation done in {elapsed:.2f}s — {len(summary_text.split())} words")

    return SummaryResult(
        summary=summary_text,
        original_word_count=original_words,
        truncated_word_count=truncated_words,
        latency_seconds=elapsed,
        model_name=settings.summarizer_model,
    )


# ── Quick manual test ─────────────────────────────────────────
if __name__ == "__main__":
    from pipeline.fetcher import fetch_article

    test_url = sys.argv[1] if len(sys.argv) > 1 else \
        "https://en.wikipedia.org/wiki/Alan_Turing"

    print(f"\nFetching article...")
    article = fetch_article(test_url)
    print(f"Fetched: '{article.title}' ({article.word_count} words)")

    print(f"\nSummarising (Path A — full article)...")
    print("Note: first run downloads model weights (~1.6 GB). Be patient.\n")

    result = summarize(article.text)

    print(f"Model:          {result.model_name}")
    print(f"Input words:    {result.original_word_count}")
    print(f"Truncated to:   {result.truncated_word_count} words")
    print(f"Latency:        {result.latency_seconds:.2f}s")
    print(f"\nSummary:")
    print("─" * 50)
    print(result.summary)
    print("─" * 50)