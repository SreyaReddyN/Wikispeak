# pipeline/vector_store.py
# ─────────────────────────────────────────────────────────────
# An in-memory vector index using FAISS.
#
# What is FAISS?
#   Facebook AI Similarity Search — a library for efficiently
#   finding the nearest vectors to a query vector.
#
#   Naive approach: compare query vector to every stored vector
#   one-by-one.  With 134 chunks that's fine.  With 1 million
#   chunks it takes minutes.  FAISS uses index structures (like
#   IVF, HNSW) to find nearest neighbours in milliseconds even
#   at massive scale.
#
#   For our use case (134 chunks per article) a flat index is
#   perfectly fast.  We use FAISS anyway because:
#   1. It's the industry standard — you'll see it everywhere
#   2. The API stays the same when you scale up later
#   3. It handles the numpy array operations correctly
#
# Why in-memory (not persistent)?
#   Each summarisation job builds a fresh index from that
#   article's chunks.  There's no need to persist it — the
#   index for "Alan Turing" is useless for "Black hole".
#   The cache layer (exact_cache.py) stores the *results*,
#   not the vectors.
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import numpy as np
import faiss
from typing import List
from dataclasses import dataclass

from config import settings
from pipeline.chunker import Chunk
from pipeline.embedder import EmbeddedChunk, embed_text, cosine_similarity

logger = logging.getLogger(__name__)


# ── Return type ───────────────────────────────────────────────
@dataclass
class RetrievedChunk:
    chunk: Chunk        # the original chunk
    score: float        # cosine similarity to the query (0.0 – 1.0)
    rank: int           # 1 = most relevant, 2 = second most, etc.


# ── Vector store class ────────────────────────────────────────
class ArticleVectorStore:
    """
    Builds a searchable FAISS index from a list of EmbeddedChunks
    and provides a retrieve() method to find the most relevant
    chunks for any query string.

    Lifecycle:
      store = ArticleVectorStore(embedded_chunks)
      results = store.retrieve("What did Turing contribute?", top_k=5)

    The store is built once per article and lives in memory for
    the duration of that summarisation job.
    """

    def __init__(self, embedded_chunks: List[EmbeddedChunk]):
        if not embedded_chunks:
            raise ValueError("Cannot build vector store from empty chunk list")

        self.embedded_chunks = embedded_chunks
        self.dimension = embedded_chunks[0].vector.shape[0]  # 384 for MiniLM

        # Build the FAISS index
        self._index = self._build_index(embedded_chunks)
        logger.info(
            f"Vector store built: {len(embedded_chunks)} vectors, "
            f"dimension={self.dimension}"
        )

    def _build_index(self, embedded_chunks: List[EmbeddedChunk]) -> faiss.Index:
        """
        Build a flat inner-product index.

        IndexFlatIP = Flat (exhaustive search) + Inner Product similarity.
        Because our vectors are L2-normalised, inner product = cosine similarity.

        "Flat" means no approximation — every query compares against every
        stored vector.  This is exact but O(n).  Fine for n=134 chunks.
        For n > 100,000 you'd switch to IndexIVFFlat or IndexHNSWFlat.
        """
        index = faiss.IndexFlatIP(self.dimension)

        # FAISS expects a 2D float32 numpy array: shape (n_vectors, dimension)
        # Stack all vectors into one matrix
        vectors = np.vstack([ec.vector for ec in embedded_chunks]).astype(np.float32)

        # Add all vectors to the index in one batch
        index.add(vectors)

        logger.debug(f"FAISS index contains {index.ntotal} vectors")
        return index

    def retrieve(self, query: str, top_k: int = None) -> List[RetrievedChunk]:
        """
        Find the top_k most relevant chunks for a query string.

        Steps:
          1. Embed the query string into a vector
          2. Ask FAISS to find the k nearest vectors to the query
          3. Return those chunks with their similarity scores

        Args:
            query:  Any string — a question, a topic, a keyword
            top_k:  How many chunks to return (default: settings.rag_top_k)

        Returns:
            List of RetrievedChunk, sorted by score descending (best first)
        """
        if top_k is None:
            top_k = settings.rag_top_k

        # Clamp top_k to the number of chunks we actually have
        top_k = min(top_k, len(self.embedded_chunks))

        # Step 1: embed the query
        query_vector = embed_text(query)

        # FAISS expects shape (1, dimension) — a 2D array even for one query
        query_matrix = query_vector.reshape(1, -1).astype(np.float32)

        # Step 2: search the index
        # Returns two arrays, each shape (1, top_k):
        #   scores[0]  = similarity scores for the top_k results
        #   indices[0] = indices into our embedded_chunks list
        scores, indices = self._index.search(query_matrix, top_k)

        # Step 3: build results
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx == -1:
                # FAISS returns -1 for empty slots (shouldn't happen with FlatIP)
                continue

            results.append(RetrievedChunk(
                chunk=self.embedded_chunks[idx].chunk,
                score=float(score),
                rank=rank,
            ))

        return results

    def retrieve_as_text(self, query: str, top_k: int = None) -> str:
        """
        Convenience method: retrieve top chunks and join their text.

        This is what gets passed directly to the BART summariser
        in the RAG path.

        Returns:
            A single string containing the top-k chunks concatenated,
            separated by newlines.
        """
        results = self.retrieve(query, top_k=top_k)
        # Sort by original chunk index so the text reads in document order
        # (FAISS returns results sorted by score, not by position in article)
        results_sorted = sorted(results, key=lambda r: r.chunk.index)
        return "\n\n".join(r.chunk.text for r in results_sorted)
    def is_query_relevant(self, query: str, threshold: float = 0.3) -> bool:
        """
        Check if the query is relevant to this article.
        If the best matching chunk scores below the threshold,
        the question is probably not about this article.
        """
        results = self.retrieve(query, top_k=1)
        if not results:
            return False
        best_score = results[0].score
        logger.info(f"Query relevance score: {best_score:.4f} (threshold: {threshold})")
        return best_score >= threshold

    def __len__(self):
        return len(self.embedded_chunks)


# ── Filter low-quality chunks ─────────────────────────────────
def filter_reference_chunks(embedded_chunks: List[EmbeddedChunk]) -> List[EmbeddedChunk]:
    """
    Remove chunks that look like bibliography or reference sections.

    As we saw in the embedder test output, chunks from the
    "References" section of Wikipedia articles score highly on
    topic queries but contain no useful prose for summarisation.

    We filter them out before building the vector store.

    Heuristic: a chunk is a reference chunk if it contains
    many short lines that look like citations (author, year, title).
    """
    filtered = []
    removed = 0

    for ec in embedded_chunks:
        text = ec.chunk.text

        # Heuristic 1: very high ratio of capital letters suggests
        # a title/header-heavy section (references, further reading)
        words = text.split()
        if len(words) < 5:
            removed += 1
            continue

        # Heuristic 2: chunks with "Retrieved", "Archived", "doi:"
        # are almost certainly bibliography entries
        reference_signals = ["Retrieved ", "Archived from", "doi:", "ISBN ", "ISSN "]
        if any(signal in text for signal in reference_signals):
            removed += 1
            continue

        filtered.append(ec)

    if removed > 0:
        logger.info(f"Filtered out {removed} reference/bibliography chunks")

    return filtered


# ── Quick manual test ─────────────────────────────────────────
if __name__ == "__main__":
    from pipeline.fetcher import fetch_article
    from pipeline.chunker import chunk_text
    from pipeline.embedder import embed_chunks

    test_url = sys.argv[1] if len(sys.argv) > 1 else \
        "https://en.wikipedia.org/wiki/Alan_Turing"

    print(f"\nBuilding full RAG pipeline for: {test_url}\n")

    # Full pipeline: fetch → chunk → embed → filter → index
    print("Step 1: Fetching article...")
    article = fetch_article(test_url)
    print(f"  '{article.title}' — {article.word_count} words")

    print("\nStep 2: Chunking...")
    chunks = chunk_text(article.text)
    print(f"  {len(chunks)} chunks created")

    print("\nStep 3: Embedding...")
    embedded = embed_chunks(chunks)
    print(f"  {len(embedded)} chunks embedded")

    print("\nStep 4: Filtering reference chunks...")
    filtered = filter_reference_chunks(embedded)
    print(f"  {len(filtered)} chunks after filtering (removed {len(embedded) - len(filtered)})")

    print("\nStep 5: Building FAISS index...")
    store = ArticleVectorStore(filtered)
    print(f"  Index built with {len(store)} vectors")

    # Test retrieval with different queries
    queries = [
        f"What did {article.title} contribute to computer science?",
        f"What happened to {article.title} during World War II?",
        f"What was {article.title}'s early life and education?",
    ]

    print(f"\n{'─' * 55}")
    for query in queries:
        print(f"\nQuery: \"{query}\"")
        results = store.retrieve(query, top_k=3)
        for r in results:
            preview = r.chunk.text[:100].replace('\n', ' ')
            print(f"  [{r.rank}] score={r.score:.4f}  chunk={r.chunk.index}: {preview}...")

    # Show the combined text that would go to BART
    print(f"\n{'─' * 55}")
    print(f"\nRetrieved text for summarisation query (first query):")
    rag_text = store.retrieve_as_text(queries[0], top_k=settings.rag_top_k)
    print(f"  Total words: {len(rag_text.split())}")
    print(f"  Preview: {rag_text[:300]}...")
    print(f"{'─' * 55}")