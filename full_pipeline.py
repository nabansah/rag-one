"""
End-to-end pipeline demonstration with detailed re-ranking impact analysis.

Runs the complete flow on test queries and logs:
- Before/after re-ranking document order and scores
- Final answers with citations
- Metrics on retrieval and re-ranking effectiveness
"""

from src.qa_chain import answer_question
from src.config import OUTPUT_DIR
from pathlib import Path


def run_full_pipeline(test_queries=None):
    """Run the full QA pipeline on test queries with detailed logging."""

    if test_queries is None:
        test_queries = [
            "machine learning algorithms",
            "how do neural networks work",
            "data science techniques",
            "information retrieval methods",
            "artificial intelligence applications",
        ]

    results = []
    results.append("=" * 100)
    results.append("FULL PIPELINE: Hybrid Retrieval → Re-ranking → LLM Generation")
    results.append("=" * 100)
    results.append("")

    for i, query in enumerate(test_queries, 1):
        results.append("\n" + "=" * 100)
        results.append(f"Query {i}: {query}")
        results.append("=" * 100)

        try:
            # Run the QA chain
            result = answer_question(query)

            # Log answer
            results.append("\n--- Generated Answer ---")
            results.append(result["answer"])

            # Log sources
            results.append("\n--- Citations ---")
            for src in result["sources"]:
                citation = src["citation"]
                source = src["source"]
                page = src["page"]
                chunk_idx = src["chunk_index"]
                results.append(f"{citation} {source} (page {page}, chunk {chunk_idx})")

            # Log retrieval metadata
            metadata = result["retrieval_metadata"]
            results.append("\n--- Retrieval & Re-ranking Metrics ---")
            results.append(f"BM25 retrieved: {metadata.get('bm25_count', 'N/A')}")
            results.append(f"Vector retrieved: {metadata.get('vector_count', 'N/A')}")
            results.append(f"After RRF fusion: {metadata.get('fused_count', 'N/A')}")
            results.append(f"After re-ranking: {metadata.get('reranked_count', 'N/A')}")

            # Log retriever contributions in top positions
            results.append("\n--- RRF Retriever Contributions ---")
            for pos in range(1, min(6, metadata.get('fused_count', 0) + 1)):
                sources_info = metadata.get("retriever_sources", {}).get(pos, {})
                retrievers = sources_info.get("retrievers", [])
                score = sources_info.get("fused_score", 0)
                if retrievers:
                    retriever_str = " + ".join(retrievers)
                    results.append(f"  Position {pos}: {retriever_str} (RRF score: {score:.4f})")

            # Log re-ranking scores
            results.append("\n--- Re-ranking Scores (Cross-Encoder) ---")
            rerank_scores = metadata.get("reranking_scores", {})
            for citation in sorted(rerank_scores.keys()):
                score = rerank_scores[citation]
                results.append(f"  {citation}: {score:.4f}")

        except Exception as e:
            results.append(f"\nError processing query: {e}")
            import traceback
            results.append(traceback.format_exc())

    # Write to file
    output_path = OUTPUT_DIR / "reranking_analysis.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results))

    print(f"\n[OK] Full pipeline results written to {output_path}")

    # Print summary to console
    print("\n".join(results))


if __name__ == "__main__":
    run_full_pipeline()
