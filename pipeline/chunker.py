# pipeline/chunker.py
# ─────────────────────────────────────────────────────────────
# Splits a long article into overlapping chunks of sentences.
#
# Why chunking exists:
#   The summariser (BART) can only see ~700 words at a time.
#   A Wikipedia article is 5,000–15,000 words.
#   Path A just truncates — it throws away 90% of the article.
#
#   Path B (RAG) solves this differently:
#     1. Split the full article into small chunks  ← this file
#     2. Embed each chunk as a vector              ← embedder.py
#     3. Store vectors in a searchable index       ← vector_store.py
#     4. At query time, retrieve the most relevant chunks
#     5. Summarise only those chunks
#
#   This way the model still only sees ~700 words, but they are
#   the 700 MOST RELEVANT words — not just the first 700.
#
# Why overlap?
#   If chunk 3 ends mid-sentence and chunk 4 starts mid-idea,
#   important context gets split across chunk boundaries.
#   Overlap means consecutive chunks share some sentences,
#   so no idea is ever completely isolated in one chunk.
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import logging
from dataclasses import dataclass, field
from typing import List

from config import settings

logger = logging.getLogger(__name__)


# ── Return type ───────────────────────────────────────────────
@dataclass
class Chunk:
    index: int          # position in the sequence: 0, 1, 2, ...
    text: str           # the chunk's full text (joined sentences)
    sentences: List[str]  # the individual sentences inside this chunk
    word_count: int     # how many words are in this chunk


# ── Sentence splitter ─────────────────────────────────────────
def _split_into_sentences(text: str) -> List[str]:
    """
    Split text into individual sentences.

    We use a regex instead of nltk.sent_tokenize() to avoid
    adding another large dependency just for sentence splitting.
    The regex handles the most common cases:

      - "Dr. Smith went..."   →  not a sentence boundary (abbreviation)
      - "...end of sentence.  Next sentence..."  →  boundary
      - "...question?  Answer..."  →  boundary
      - "...exclamation!  Next..."  →  boundary

    How the regex works:
      (?<!\w\.\w.)    negative lookbehind: not preceded by  w.w.  (e.g. U.S.A.)
      (?<![A-Z][a-z]\.)  not preceded by  Xy.  (e.g. Dr. Mr. vs.)
      (?<=\.|\?|!)    positive lookbehind: preceded by . ? or !
      \s+             followed by whitespace
    """
    # Pattern: split on sentence-ending punctuation followed by whitespace,
    # but not on common abbreviations
    sentence_endings = re.compile(
        r'(?<!\w\.\w.)'          # not an acronym like U.S.A.
        r'(?<![A-Z][a-z]\.)'     # not an abbreviation like Dr. or Mr.
        r'(?<=\.|\?|!)'          # must end with . ? or !
        r'\s+'                   # followed by whitespace
    )

    sentences = sentence_endings.split(text)

    # Clean up: remove empty strings and strip whitespace from each sentence
    sentences = [s.strip() for s in sentences if s.strip()]

    return sentences


# ── Main public function ──────────────────────────────────────
def chunk_text(text: str) -> List[Chunk]:
    """
    Split article text into overlapping sentence-window chunks.

    Args:
        text: The cleaned article text from fetcher.py

    Returns:
        List of Chunk objects, ordered as they appear in the article

    Example with chunk_size=3, chunk_overlap=1:
      Sentences: [S1, S2, S3, S4, S5, S6, S7]

      Chunk 0: [S1, S2, S3]
      Chunk 1: [S3, S4, S5]   ← S3 overlaps with chunk 0
      Chunk 2: [S5, S6, S7]   ← S5 overlaps with chunk 1

    The step between chunk starts = chunk_size - chunk_overlap
    So with size=3, overlap=1:  step = 3 - 1 = 2
    Chunk 0 starts at index 0, chunk 1 at index 2, chunk 2 at 4...
    """
    if not text or not text.strip():
        raise ValueError("Cannot chunk empty text")

    chunk_size = settings.chunk_size
    chunk_overlap = settings.chunk_overlap

    # Validate settings make sense
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than "
            f"chunk_size ({chunk_size}). "
            f"Otherwise chunks never advance and you get an infinite loop."
        )

    # Step 1: split into sentences
    sentences = _split_into_sentences(text)
    total_sentences = len(sentences)
    logger.info(f"Split article into {total_sentences} sentences")

    if total_sentences == 0:
        raise ValueError("No sentences found in text after splitting")

    # Step 2: slide a window of size chunk_size across the sentences
    step = chunk_size - chunk_overlap
    chunks = []
    chunk_index = 0

    for start in range(0, total_sentences, step):
        end = start + chunk_size
        window = sentences[start:end]

        # Skip chunks that are too small to be useful
        # (this handles the last window which may be a partial chunk)
        if len(window) < 2:
            break

        chunk_text_str = " ".join(window)
        word_count = len(chunk_text_str.split())

        chunks.append(Chunk(
            index=chunk_index,
            text=chunk_text_str,
            sentences=window,
            word_count=word_count,
        ))
        chunk_index += 1

    logger.info(
        f"Created {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap}, step={step})"
    )

    return chunks


# ── Helper: summarise chunk statistics ───────────────────────
def describe_chunks(chunks: List[Chunk]) -> None:
    """
    Print a summary of chunk statistics.
    Useful during development to understand what chunking produced.
    """
    if not chunks:
        print("No chunks.")
        return

    word_counts = [c.word_count for c in chunks]
    avg_words = sum(word_counts) / len(word_counts)
    min_words = min(word_counts)
    max_words = max(word_counts)
    total_words = sum(word_counts)

    print(f"  Total chunks:    {len(chunks)}")
    print(f"  Avg words/chunk: {avg_words:.0f}")
    print(f"  Min words/chunk: {min_words}")
    print(f"  Max words/chunk: {max_words}")
    print(f"  Total words:     {total_words}")
    print(f"  (includes overlap — words appear in multiple chunks)")


# ── Quick manual test ─────────────────────────────────────────
if __name__ == "__main__":
    from pipeline.fetcher import fetch_article

    test_url = sys.argv[1] if len(sys.argv) > 1 else \
        "https://en.wikipedia.org/wiki/Alan_Turing"

    print(f"\nFetching article...")
    article = fetch_article(test_url)
    print(f"Fetched: '{article.title}' ({article.word_count} words)\n")

    print(f"Chunking with size={settings.chunk_size}, overlap={settings.chunk_overlap}...")
    chunks = chunk_text(article.text)

    print(f"\nChunk statistics:")
    describe_chunks(chunks)

    print(f"\nFirst 3 chunks preview:")
    print("─" * 50)
    for chunk in chunks[:3]:
        print(f"\n[Chunk {chunk.index}] ({chunk.word_count} words)")
        # Show first 150 chars of each chunk
        preview = chunk.text[:150] + "..." if len(chunk.text) > 150 else chunk.text
        print(preview)

    print("\n─" * 50)
    print(f"\nOverlap check — last sentence of chunk 0:")
    print(f"  >> {chunks[0].sentences[-1][:80]}...")
    print(f"First sentence of chunk 1:")
    print(f"  >> {chunks[1].sentences[0][:80]}...")
    same = chunks[0].sentences[-1] == chunks[1].sentences[0]
    print(f"  Match (overlap working): {same}")