# run_pipeline.py
# ─────────────────────────────────────────────────────────────
# Phase 1 end-to-end test.
#
# Runs the complete WikiSpeak++ pipeline:
#   URL → fetch → chunk → embed → retrieve
#       → Path A summary (full article truncated)
#       → Path B summary (RAG retrieval)
#       → TTS audio for both
#       → Side-by-side comparison
#
# Usage:
#   python3 run_pipeline.py
#   python3 run_pipeline.py "https://en.wikipedia.org/wiki/Black_hole"
# ─────────────────────────────────────────────────────────────

import sys
import os
import time
import logging

# ── Logging setup ─────────────────────────────────────────────
# basicConfig sets up a simple console logger.
# We set level=INFO so we see progress messages from each module.
# Format shows the module name so you can trace which file logged what.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-30s  %(message)s",
    datefmt="%H:%M:%S",
)
# Silence the noisy HuggingFace/transformers progress logs
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

logger = logging.getLogger("run_pipeline")

# ── Imports ───────────────────────────────────────────────────
from pipeline.fetcher import fetch_article, ArticleNotFoundError, FetchError
from pipeline.chunker import chunk_text
from pipeline.embedder import embed_chunks
from pipeline.vector_store import ArticleVectorStore, filter_reference_chunks
from pipeline.summarizer import summarize, SummaryResult
from workers.tts import text_to_speech
from config import settings


# ── Helpers ───────────────────────────────────────────────────
def print_header(title: str) -> None:
    width = 60
    print(f"\n{'═' * width}")
    print(f"  {title}")
    print(f"{'═' * width}")

def print_section(title: str) -> None:
    print(f"\n── {title} {'─' * (55 - len(title))}")

def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds // 60)}m {seconds % 60:.0f}s"


# ── Main pipeline ─────────────────────────────────────────────
def run(url: str) -> None:
    total_start = time.time()

    print_header("WikiSpeak++ — Full Pipeline Run")
    print(f"  URL: {url}")
    print(f"  Model: {settings.summarizer_model}")
    print(f"  Chunk size: {settings.chunk_size}  Overlap: {settings.chunk_overlap}")
    print(f"  RAG top-k: {settings.rag_top_k}")

    # ── Step 1: Fetch ─────────────────────────────────────────
    print_section("Step 1: Fetching article")
    try:
        article = fetch_article(url)
    except (ArticleNotFoundError, FetchError, ValueError) as e:
        print(f"\n  ERROR: {e}")
        sys.exit(1)

    print(f"  Title:      {article.title}")
    print(f"  Word count: {article.word_count:,}")
    print(f"  URL:        {article.url}")

    # ── Step 2: Chunk ─────────────────────────────────────────
    print_section("Step 2: Chunking article")
    chunks = chunk_text(article.text)
    print(f"  Chunks created: {len(chunks)}")
    avg_words = sum(c.word_count for c in chunks) / len(chunks)
    print(f"  Avg words/chunk: {avg_words:.0f}")

    # ── Step 3: Embed ─────────────────────────────────────────
    print_section("Step 3: Embedding chunks")
    embedded = embed_chunks(chunks)
    filtered = filter_reference_chunks(embedded)
    print(f"  Embedded: {len(embedded)} chunks")
    print(f"  After filtering: {len(filtered)} chunks")

    # ── Step 4: Build vector store ────────────────────────────
    print_section("Step 4: Building FAISS index")
    store = ArticleVectorStore(filtered)
    print(f"  Index ready: {len(store)} vectors, dimension=384")

    # ── Step 5: Path A — full article summarisation ───────────
    print_section("Step 5: Path A — Full article summarisation")
    print("  (truncates to first ~700 words, then runs BART)")
    path_a_start = time.time()
    result_a = summarize(article.text)
    path_a_time = time.time() - path_a_start

    print(f"\n  Input words:    {result_a.original_word_count:,}")
    print(f"  Truncated to:   {result_a.truncated_word_count:,} words")
    print(f"  Summary words:  {len(result_a.summary.split())}")
    print(f"  Latency:        {format_time(result_a.latency_seconds)}")
    print(f"\n  Summary (Path A):")
    print(f"  {'─' * 54}")
    # Word-wrap the summary at 56 chars for clean terminal display
    words = result_a.summary.split()
    line = "  "
    for word in words:
        if len(line) + len(word) > 58:
            print(line)
            line = "  " + word + " "
        else:
            line += word + " "
    if line.strip():
        print(line)
    print(f"  {'─' * 54}")

    # ── Step 6: Path B — RAG summarisation ───────────────────
    print_section("Step 6: Path B — RAG summarisation")
    print("  (retrieves top-5 relevant chunks, then runs BART)")

    # Build a query from the article title
    rag_query = f"Main contributions, life, and significance of {article.title}"
    print(f"  Query: \"{rag_query}\"")

    # Retrieve most relevant chunks
    retrieved_text = store.retrieve_as_text(rag_query, top_k=settings.rag_top_k)
    retrieved_words = len(retrieved_text.split())
    print(f"  Retrieved: {retrieved_words} words from {settings.rag_top_k} chunks")

    # Show which chunks were selected
    retrieved_chunks = store.retrieve(rag_query, top_k=settings.rag_top_k)
    chunk_indices = sorted([r.chunk.index for r in retrieved_chunks])
    print(f"  Chunk indices used: {chunk_indices}  (spread across article)")

    path_b_start = time.time()
    result_b = summarize(retrieved_text)
    path_b_time = time.time() - path_b_start

    print(f"\n  Input words:    {result_b.original_word_count:,}")
    print(f"  Summary words:  {len(result_b.summary.split())}")
    print(f"  Latency:        {format_time(result_b.latency_seconds)}")
    print(f"\n  Summary (Path B):")
    print(f"  {'─' * 54}")
    words = result_b.summary.split()
    line = "  "
    for word in words:
        if len(line) + len(word) > 58:
            print(line)
            line = "  " + word + " "
        else:
            line += word + " "
    if line.strip():
        print(line)
    print(f"  {'─' * 54}")

    # ── Step 7: TTS for both paths ────────────────────────────
    print_section("Step 7: Text-to-speech")
    safe_title = article.title.replace(" ", "_").lower()

    print(f"  Converting Path A summary to audio...")
    audio_a = text_to_speech(result_a.summary, filename=f"{safe_title}_path_a")
    print(f"  Saved: {audio_a.file_path}  ({audio_a.file_size_kb:.0f} KB)")

    print(f"  Converting Path B summary to audio...")
    audio_b = text_to_speech(result_b.summary, filename=f"{safe_title}_path_b")
    print(f"  Saved: {audio_b.file_path}  ({audio_b.file_size_kb:.0f} KB)")

    # ── Step 8: Comparison report ─────────────────────────────
    total_time = time.time() - total_start
    print_header("Comparison Report")

    print(f"\n  Article: '{article.title}' ({article.word_count:,} words)")
    print(f"\n  {'Metric':<28} {'Path A':>12} {'Path B':>12}")
    print(f"  {'─' * 54}")
    print(f"  {'Input words seen by BART':<28} {result_a.truncated_word_count:>12,} {result_b.original_word_count:>12,}")
    print(f"  {'% of article seen':<28} {result_a.truncated_word_count/article.word_count*100:>11.1f}% {result_b.original_word_count/article.word_count*100:>11.1f}%")
    print(f"  {'Summary words':<28} {len(result_a.summary.split()):>12} {len(result_b.summary.split()):>12}")
    print(f"  {'BART latency':<28} {format_time(result_a.latency_seconds):>12} {format_time(result_b.latency_seconds):>12}")
    print(f"  {'Audio size (KB)':<28} {audio_a.file_size_kb:>11.0f} {audio_b.file_size_kb:>11.0f}")
    print(f"\n  Total pipeline time: {format_time(total_time)}")
    print(f"  (includes model loading — subsequent runs skip that step)")

    print(f"\n  Listen to the results:")
    print(f"  Path A:  open \"{audio_a.file_path}\"")
    print(f"  Path B:  open \"{audio_b.file_path}\"")
    print(f"\n{'═' * 60}\n")


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else \
        "https://en.wikipedia.org/wiki/Alan_Turing"
    run(url)