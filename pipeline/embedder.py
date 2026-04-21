# pipeline/embedder.py
# ─────────────────────────────────────────────────────────────
# Converts text chunks into embedding vectors using
# sentence-transformers.
#
# What is an embedding?
#   A vector is just a list of numbers, e.g. [0.12, -0.87, 0.34, ...]
#   For all-MiniLM-L6-v2, each vector has 384 numbers.
#
#   The key property: semantically similar text produces vectors
#   that are close together in 384-dimensional space.
#
#   "Turing worked at Bletchley Park"
#   "He was stationed at the codebreaking centre during the war"
#   → these two sentences have very similar vectors
#   → cosine similarity between them will be close to 1.0
#
#   "The quick brown fox jumps over the lazy dog"
#   → this has a very different vector from both sentences above
#   → cosine similarity will be close to 0.0
#
# Why all-MiniLM-L6-v2?
#   - Small: ~80 MB (vs 1.6 GB for BART)
#   - Fast:  embeds 134 chunks in ~2 seconds on CPU
#   - Good:  strong performance on semantic similarity tasks
#   - It was specifically designed for sentence-level similarity,
#     not document classification or generation
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import logging
import numpy as np
from typing import List
from dataclasses import dataclass

from sentence_transformers import SentenceTransformer

from config import settings
from pipeline.chunker import Chunk

logger = logging.getLogger(__name__)


# ── Return type ───────────────────────────────────────────────
@dataclass
class EmbeddedChunk:
    chunk: Chunk                # the original chunk (text + metadata)
    vector: np.ndarray          # shape: (384,) — the embedding vector


# ── Model loader (singleton) ──────────────────────────────────
# Same pattern as summarizer.py — load once, reuse forever.

_embed_model = None


def _get_embed_model() -> SentenceTransformer:
    global _embed_model

    if _embed_model is None:
        import torch
        if hasattr(torch.backends, 'mps'):
            torch.backends.mps.enabled = False

        logger.info(f"Loading embedding model: {settings.embedding_model}")
        start = time.time()
        _embed_model = SentenceTransformer(settings.embedding_model, device="cpu")
        elapsed = time.time() - start
        logger.info(f"Embedding model loaded in {elapsed:.1f}s")

    return _embed_model


# ── Main public function ──────────────────────────────────────
def embed_chunks(chunks: List[Chunk]) -> List[EmbeddedChunk]:
    """
    Convert a list of Chunk objects into EmbeddedChunk objects.

    Each chunk's text is passed through the sentence-transformer
    model which outputs a 384-dimensional vector.

    We embed all chunks in one batch call — this is much faster
    than embedding them one at a time because the model can
    parallelise the computation across the batch.

    Args:
        chunks: List of Chunk objects from chunker.py

    Returns:
        List of EmbeddedChunk objects, same order as input
    """
    if not chunks:
        raise ValueError("Cannot embed empty chunk list")

    model = _get_embed_model()

    # Extract just the text strings for batch embedding
    texts = [chunk.text for chunk in chunks]

    logger.info(f"Embedding {len(texts)} chunks...")
    start = time.time()

    # encode() is the main SentenceTransformer method.
    # show_progress_bar=True prints a tqdm progress bar —
    # helpful when embedding hundreds of chunks.
    # Returns a numpy array of shape (num_chunks, 384)
    vectors = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,          # process 32 chunks at a time
        normalize_embeddings=True,  # L2-normalize so cosine similarity
                                    # = dot product (faster to compute)
    )

    elapsed = time.time() - start
    logger.info(f"Embedded {len(chunks)} chunks in {elapsed:.2f}s")

    # Pair each chunk with its vector
    embedded = [
        EmbeddedChunk(chunk=chunk, vector=vectors[i])
        for i, chunk in enumerate(chunks)
    ]

    return embedded


# ── Single text embedding (used by cache layer) ───────────────
def embed_text(text: str) -> np.ndarray:
    """
    Embed a single string and return its vector.

    Used by the semantic cache layer (cache/semantic_cache.py)
    to embed incoming query titles for similarity comparison.

    Returns:
        numpy array of shape (384,)
    """
    model = _get_embed_model()
    vector = model.encode(
        text,
        normalize_embeddings=True,
    )
    return vector


# ── Cosine similarity ─────────────────────────────────────────
def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    Because we normalise embeddings (normalize_embeddings=True above),
    cosine similarity is just the dot product.

    Returns a float between -1.0 and 1.0:
      1.0  = identical meaning
      0.0  = unrelated
     -1.0  = opposite meaning (rare in practice)

    Typical ranges for sentence similarity:
      > 0.9  = very similar (near-duplicate)
      > 0.7  = related topic
      < 0.5  = unrelated
    """
    # np.dot on two L2-normalised vectors = cosine similarity
    return float(np.dot(vec_a, vec_b))


# ── Quick manual test ─────────────────────────────────────────
if __name__ == "__main__":
    from pipeline.fetcher import fetch_article
    from pipeline.chunker import chunk_text

    test_url = sys.argv[1] if len(sys.argv) > 1 else \
        "https://en.wikipedia.org/wiki/Alan_Turing"

    print(f"\nFetching and chunking article...")
    article = fetch_article(test_url)
    chunks = chunk_text(article.text)
    print(f"Got {len(chunks)} chunks from '{article.title}'\n")

    print("Embedding all chunks...")
    embedded = embed_chunks(chunks)

    print(f"\nEmbedding results:")
    print(f"  Chunks embedded:  {len(embedded)}")
    print(f"  Vector shape:     {embedded[0].vector.shape}")
    print(f"  Vector dtype:     {embedded[0].vector.dtype}")

    # Show that the vectors are normalised (magnitude ≈ 1.0)
    mag = float(np.linalg.norm(embedded[0].vector))
    print(f"  Vector magnitude: {mag:.6f}  (should be ~1.0 — normalised)")

    # Demonstrate semantic similarity
    print(f"\nSemantic similarity demo:")
    print(f"  Comparing chunk 0 vs chunk 1 (consecutive, likely related):")
    sim_01 = cosine_similarity(embedded[0].vector, embedded[1].vector)
    print(f"  Similarity: {sim_01:.4f}")

    print(f"\n  Comparing chunk 0 vs chunk 50 (far apart, likely less related):")
    if len(embedded) > 50:
        sim_050 = cosine_similarity(embedded[0].vector, embedded[50].vector)
        print(f"  Similarity: {sim_050:.4f}")

    # Show what "find most relevant chunks for a query" looks like
    query = f"What did {article.title} contribute to computer science?"
    print(f"\nQuery: '{query}'")
    print("Top 3 most relevant chunks:")

    query_vec = embed_text(query)
    scored = [
        (cosine_similarity(query_vec, ec.vector), ec.chunk)
        for ec in embedded
    ]
    scored.sort(key=lambda x: x[0], reverse=True)

    print("─" * 50)
    for score, chunk in scored[:3]:
        preview = chunk.text[:120] + "..."
        print(f"\n[Score: {score:.4f}] Chunk {chunk.index}")
        print(preview)
    print("─" * 50)