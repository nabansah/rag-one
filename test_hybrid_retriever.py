"""
Test hybrid retriever using RRF to fuse BM25 and vector search.

Uses the same test queries from Phase 2, showing:
- Individual results from BM25 and vector search
- Fused results via RRF
- Which underlying retriever "won" each fused position
"""

from src.chunking import load_chunks
from src.retrievers import build_bm25_retriever, build_vector_retriever
from src.hybrid_retriever import hybrid_retrieve
from src.config import OUTPUT_DIR, VECTOR_K, BM25_K, RERANK_BATCH_SIZE
from pathlib import Path


def test_hybrid_retriever(test_queries=None):
    """Test hybrid retriever on test queries."""

    # Load persisted chunks
    chunks = load_chunks()
    print(f"\nLoaded {len(chunks)} chunks\n")

    # Use same test queries as Phase 2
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
    vector_retriever = vectorstore

    # Run hybrid retriever tests
    results = []
    results.append("=" * 120)
    results.append("HYBRID RETRIEVER (RRF) COMPARISON: BM25 + Vector Search Fusion")
    results.append("=" * 120)
    results.append(f"Total chunks: {len(chunks)}")
    results.append(f"Top-k per retriever before fusion: {RERANK_BATCH_SIZE}")
    results.append(f"RRF parameter (k): 60")
    results.append("")

    for i, query in enumerate(test_queries, 1):
        results.append(f"\n{'='*120}")
        results.append(f"Query {i}: {query}")
        results.append(f"{'='*120}")

        try:
            # Run hybrid retrieval
            fused_docs, metadata = hybrid_retrieve(
                bm25_retriever,
                vector_retriever,
                query,
                k=RERANK_BATCH_SIZE
            )

            results.append(f"\nMetadata:")
            results.append(f"  BM25 results: {metadata['bm25_count']}")
            results.append(f"  Vector results: {metadata['vector_count']}")
            results.append(f"  Fused results: {metadata['fused_count']}")

            results.append(f"\n--- Fused Results (Ranked by RRF Score) ---")
            for pos, doc in enumerate(fused_docs, 1):
                source = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "unknown")
                chunk_idx = doc.metadata.get("chunk_index", "unknown")
                preview = doc.page_content[:100].replace("\n", " ")

                # Get retriever source info
                source_info = metadata["retriever_sources"].get(pos, {})
                retrievers = source_info.get("retrievers", [])
                fused_score = source_info.get("fused_score", 0)

                retriever_str = " + ".join(retrievers) if len(retrievers) > 1 else (retrievers[0] if retrievers else "Unknown")
                results.append(f"{pos}. [{retriever_str}] score={fused_score:.4f} [p.{page}] {Path(source).name} (chunk {chunk_idx})")
                results.append(f"   {preview}...")

            results.append("\n--- Retriever Contribution Analysis ---")
            bm25_wins = sum(1 for s in metadata["retriever_sources"].values() if "BM25" in s["retrievers"])
            vector_wins = sum(1 for s in metadata["retriever_sources"].values() if "Vector" in s["retrievers"])
            both_present = sum(1 for s in metadata["retriever_sources"].values() if len(s["retrievers"]) > 1)

            results.append(f"Positions where BM25 contributed: {bm25_wins}")
            results.append(f"Positions where Vector contributed: {vector_wins}")
            results.append(f"Positions with both retrievers: {both_present}")

        except Exception as e:
            results.append(f"Error: {e}")
            import traceback
            results.append(traceback.format_exc())

    # Write to file
    output_path = OUTPUT_DIR / "hybrid_comparison.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results))

    print(f"\n[OK] Hybrid retriever results written to {output_path}")

    # Print summary
    print("\n".join(results))


if __name__ == "__main__":
    test_hybrid_retriever()
