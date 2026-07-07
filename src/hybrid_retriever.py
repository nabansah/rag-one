"""
Hybrid retriever using Reciprocal Rank Fusion (RRF) to fuse BM25 and vector search results.

RRF combines multiple ranked lists by assigning each document a score based on its rank
in each list, then fuses them into a single ranking. This approach captures both keyword
relevance (BM25) and semantic similarity (vector search).
"""

from typing import List, Dict, Tuple, Any
from langchain_core.documents import Document


def get_doc_key(doc: Document) -> Tuple[str, int, int]:
    """
    Extract a composite key from a document for deduplication.

    Uses (source, page, chunk_index) to uniquely identify chunks across sources.
    Avoids content-based dedup which can collide when different chunks have similar text.
    """
    source = doc.metadata.get("source", "unknown")
    page = doc.metadata.get("page", 0)
    chunk_index = doc.metadata.get("chunk_index", 0)
    return (source, page, chunk_index)


def reciprocal_rank_fusion(
    ranked_lists: List[List[Document]],
    k: int = 60
) -> List[Tuple[Document, float]]:
    """
    Implement Reciprocal Rank Fusion (RRF) for N ranked lists.

    RRF formula: score = sum(1 / (k + rank)) for each list where doc appears.

    Args:
        ranked_lists: List of ranked document lists from different retrievers
        k: Parameter in RRF formula (default 60, commonly used in literature)

    Returns:
        List of (Document, score) tuples sorted by fused score (descending)
    """
    if not ranked_lists:
        return []

    if not any(ranked_lists):
        return []

    # Track which retriever each document came from (for analysis)
    doc_sources = {}  # key -> set of retriever indices
    doc_scores = {}   # key -> list of scores from each retriever
    doc_object = {}   # key -> original Document object

    # Process each ranked list
    for retriever_idx, ranked_list in enumerate(ranked_lists):
        for rank, doc in enumerate(ranked_list, start=1):
            key = get_doc_key(doc)

            if key not in doc_scores:
                doc_scores[key] = [0.0] * len(ranked_lists)
                doc_sources[key] = set()
                doc_object[key] = doc

            # RRF score: 1 / (k + rank)
            score = 1.0 / (k + rank)
            doc_scores[key][retriever_idx] = score
            doc_sources[key].add(retriever_idx)

    # Calculate total fused scores
    fused_results = []
    for key in doc_scores:
        total_score = sum(doc_scores[key])
        fused_results.append((doc_object[key], total_score, key, doc_sources[key]))

    # Sort by fused score (descending)
    fused_results.sort(key=lambda x: x[1], reverse=True)

    # Return results with metadata about source retrievers
    return [(doc, score) for doc, score, key, sources in fused_results], fused_results


def hybrid_retrieve(
    bm25_retriever,
    vector_retriever,
    query: str,
    k: int = 15,
    rrf_k: int = 60
) -> Tuple[List[Document], Dict[str, Any]]:
    """
    Perform hybrid retrieval combining BM25 and vector search via RRF.

    Args:
        bm25_retriever: BM25 retriever
        vector_retriever: Vector search retriever (LangChain retriever)
        query: Query string
        k: Number of results to retrieve from each method before fusion
        rrf_k: RRF parameter (default 60)

    Returns:
        Tuple of (fused_documents, metadata_dict) where metadata includes:
        - individual BM25 and vector results
        - which retriever "won" each position
        - individual component scores
    """
    # Get results from both retrievers
    bm25_docs = bm25_retriever.invoke(query)[:k]
    vector_docs = vector_retriever.invoke(query)[:k]

    # Fuse via RRF
    fused, detailed = reciprocal_rank_fusion(
        [bm25_docs, vector_docs],
        k=rrf_k
    )

    # Extract just the documents
    fused_docs = [doc for doc, _ in fused]

    # Build metadata for analysis
    metadata = {
        "bm25_count": len(bm25_docs),
        "vector_count": len(vector_docs),
        "fused_count": len(fused_docs),
        "retriever_sources": {}  # position -> which retriever(s) contributed
    }

    # Track which retrievers "won" each position
    for pos, (doc, score, key, sources) in enumerate(detailed, start=1):
        retriever_names = []
        if 0 in sources:
            retriever_names.append("BM25")
        if 1 in sources:
            retriever_names.append("Vector")
        metadata["retriever_sources"][pos] = {
            "retrievers": retriever_names,
            "fused_score": score
        }

    return fused_docs, metadata
