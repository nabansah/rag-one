"""
Re-ranking module using cross-encoder models.

Cross-encoders are transformer models that jointly encode a query and document
to produce a relevance score. Unlike bi-encoders (used in vector search), they
can capture complex interactions between query and document, resulting in more
accurate relevance judgments for ranking tasks.
"""

from typing import List, Tuple
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from src.config import RERANKER_MODEL

# Module-level singleton to avoid reloading the expensive model on each call
_reranker = None


def get_reranker() -> CrossEncoder:
    """
    Get or initialize the cross-encoder model (singleton pattern).

    Loading a transformer model is expensive (~1-2 seconds), so we cache it
    at module level. The first call initializes, subsequent calls return cached.
    """
    global _reranker
    if _reranker is None:
        print(f"Loading cross-encoder model: {RERANKER_MODEL}")
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def rerank_results(
    query: str,
    documents: List[Document],
    top_k: int = 5
) -> List[Tuple[Document, float]]:
    """
    Re-rank documents using a cross-encoder model.

    Args:
        query: The search query
        documents: List of documents to re-rank (typically 10-15 from retrieval)
        top_k: Number of top results to return after re-ranking (default 5)

    Returns:
        List of (document, score) tuples sorted by re-ranker score (descending)
    """
    if not documents:
        return []

    reranker = get_reranker()

    # Prepare pairs of (query, document_text) for the cross-encoder
    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    # Score all pairs
    scores = reranker.predict(pairs)

    # Sort by score and return top_k
    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked[:top_k]
