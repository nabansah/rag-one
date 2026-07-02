"""
Compare BM25 and vector retrievers side by side.

Tests both retrievers on a set of queries spanning exact-term, paraphrased,
and mixed cases. Outputs results to outputs/retriever_comparison.txt.
"""

from src.chunking import load_chunks
from src.retrievers import build_bm25_retriever, build_vector_retriever
from src.config import OUTPUT_DIR, VECTOR_K, BM25_K
from pathlib import Path


def compare_retrievers(test_queries=None):
    """Compare BM25 and vector retrievers on test queries."""

    # Load persisted chunks
    chunks = load_chunks()
    print(f"\nLoaded {len(chunks)} chunks\n")

    # Default test queries (adapt based on actual PDF content)
    if test_queries is None:
        test_queries = [
            "machine learning algorithms",
            "how do neural networks work",
            "data science techniques",
            "information retrieval methods",
            "artificial intelligence applications",
            "deep learning frameworks",
            "training and optimization",
            "natural language processing",
        ]

    # Build retrievers
    print("Building BM25 retriever...")
    bm25_retriever = build_bm25_retriever(chunks, k=BM25_K)

    print("Building vector retriever (may take a moment for embeddings)...")
    vectorstore = build_vector_retriever(chunks, k=VECTOR_K)

    # Run comparisons
    results = []
    results.append("=" * 100)
    results.append("RETRIEVER COMPARISON: BM25 vs. Vector Search")
    results.append("=" * 100)
    results.append(f"Total chunks: {len(chunks)}")
    results.append(f"Top-k results: {VECTOR_K}")
    results.append("")

    for i, query in enumerate(test_queries, 1):
        results.append(f"\n{'='*100}")
        results.append(f"Query {i}: {query}")
        results.append(f"{'='*100}")

        # BM25 results
        results.append("\n--- BM25 Results ---")
        try:
            bm25_docs = bm25_retriever.invoke(query)
            for j, doc in enumerate(bm25_docs, 1):
                source = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "unknown")
                chunk_idx = doc.metadata.get("chunk_index", "unknown")
                preview = doc.page_content[:100].replace("\n", " ")
                results.append(f"{j}. [p.{page}] {Path(source).name} (chunk {chunk_idx})")
                results.append(f"   {preview}...")
        except Exception as e:
            results.append(f"Error: {e}")

        # Vector search results
        results.append("\n--- Vector Search Results ---")
        try:
            # Use similarity_search_with_score to get relevance scores
            vector_docs = vectorstore.vectorstore.similarity_search_with_score(query, k=VECTOR_K)
            for j, (doc, score) in enumerate(vector_docs, 1):
                source = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "unknown")
                chunk_idx = doc.metadata.get("chunk_index", "unknown")
                preview = doc.page_content[:100].replace("\n", " ")
                results.append(f"{j}. [p.{page}, score={score:.4f}] {Path(source).name} (chunk {chunk_idx})")
                results.append(f"   {preview}...")
        except Exception as e:
            results.append(f"Error: {e}")

        # Comparison
        results.append("\n--- Analysis ---")
        try:
            bm25_docs = bm25_retriever.invoke(query)
            vector_docs_list = [doc for doc, _ in vectorstore.vectorstore.similarity_search_with_score(query, k=VECTOR_K)]

            bm25_sources = {(d.metadata.get("source"), d.metadata.get("page")) for d in bm25_docs}
            vector_sources = {(d.metadata.get("source"), d.metadata.get("page")) for d in vector_docs_list}

            overlap = bm25_sources & vector_sources
            bm25_only = bm25_sources - vector_sources
            vector_only = vector_sources - bm25_sources

            results.append(f"Overlap (both retrievers): {len(overlap)} documents")
            results.append(f"BM25 only: {len(bm25_only)} documents")
            results.append(f"Vector only: {len(vector_only)} documents")
        except Exception as e:
            results.append(f"Error in comparison: {e}")

    # Write to file
    output_path = OUTPUT_DIR / "retriever_comparison.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results))

    print(f"\n[OK] Comparison results written to {output_path}")

    # Print summary
    print("\n".join(results))


if __name__ == "__main__":
    compare_retrievers()
