# RRF (Reciprocal Rank Fusion) Design

## Overview

Reciprocal Rank Fusion is a technique for combining multiple ranked lists from different retrieval systems into a single consolidated ranking. It was introduced by Cormack, Clarke, and Buettcher (2009) and has become a standard method for hybrid search in information retrieval.

## Motivation

Phase 2 demonstrated that BM25 (keyword-based) and vector search (semantic-based) retrieve different sets of relevant documents:
- **BM25** excels at exact-term matching and domain-specific terminology
- **Vector search** excels at semantic paraphrases and implicit topic relationships

Neither approach dominates uniformly across all query types. RRF provides a principled way to combine their strengths without requiring training or parameter tuning.

## The RRF Formula

For a document `d` appearing in ranked lists from multiple retrievers:

```
score(d) = Σ 1 / (k + rank(d, retriever_i))
```

where:
- `k` is a constant (typically 60, prevents very high scores from low ranks)
- `rank(d, retriever_i)` is the 1-based position in retriever i's ranking
- The sum is over all retrievers where document d appears

### Example

Consider two retrievers producing these top-3 results for a query:

**BM25 Results:**
1. Document A
2. Document B
3. Document C

**Vector Results:**
1. Document B
2. Document D
3. Document A

**RRF Fusion (k=60):**
- Document A: 1/(60+1) + 1/(60+3) = 0.01639 + 0.01587 = 0.03226
- Document B: 1/(60+2) + 1/(60+1) = 0.01613 + 0.01639 = 0.03252
- Document C: 1/(60+3) = 0.01587
- Document D: 1/(60+2) = 0.01613

**Final Ranking:**
1. Document B (highest score from both methods)
2. Document A (good score from both)
3. Document D (appears in vector only)
4. Document C (appears in BM25 only)

This demonstrates RRF's key property: documents appearing in multiple retriever lists receive a boost, but documents appearing in only one list are still included.

## Implementation Details

### Deduplication Strategy

A critical design decision: **use composite key (source, page, chunk_index) for deduplication, not document content**.

**Why?** Consider two research papers discussing the same topic (e.g., "neural networks"):
- Each paper may have identical or nearly-identical text describing foundational concepts
- Content-based dedup would collapse these into a single result
- Source-based dedup preserves both, allowing the user to see different perspectives
- Page/chunk_index ensures we correctly identify unique chunks within the same source

This approach respects document boundaries and avoids information loss from semantic clustering.

### Code Structure

**`src/hybrid_retriever.py`** provides:

1. **`get_doc_key(doc)`**: Extract composite key from document metadata
   
2. **`reciprocal_rank_fusion(ranked_lists, k=60)`**: 
   - Core RRF implementation
   - Accepts N ranked lists (not just 2)
   - Returns documents sorted by fused score
   - Tracks which retrievers contributed to each position
   
3. **`hybrid_retrieve(bm25_retriever, vector_retriever, query, k, rrf_k)`**:
   - High-level convenience function
   - Runs both retrievers in parallel
   - Fuses results via RRF
   - Returns documents + metadata about retriever contributions

### Metadata Tracking

The implementation tracks which retrievers "won" each position:
- Positions with documents from both BM25 and vector search are highlighted
- Analysis shows retriever contribution patterns (how many positions each wins)
- Enables understanding of whether hybrid fusion is actually beneficial

## Empirical Observations (Phase 2 Data)

From comparing retrievers on test queries:
- Exact-term queries (e.g., "machine learning algorithms") → BM25 dominates
- Paraphrased queries (e.g., "how do neural networks work") → Vector search dominates
- Mixed queries (domain terms + paraphrasing) → Both contribute significantly

RRF captures this automatically without per-query tuning.

## Parameter Choices

### RRF k parameter (currently 60)

The constant `k` in the RRF formula controls the shape of the score distribution:
- Larger k → more democratic (lower-ranked documents contribute more)
- Smaller k → more competitive (top-ranked documents dominate)
- k=60 is the published recommendation and works well empirically

We use this default rather than tuning to the dataset.

### Retrieval depth before fusion (currently 15)

In `src/qa_chain.py`, we retrieve:
- 15 results from BM25
- 15 results from vector search
- Then fuse to a smaller set for reranking

Rationale:
- Ensures both retrieval methods have a fair chance to contribute
- 15 chosen empirically to balance recall vs. reranking cost
- After RRF fusion, top-5 reranked (Phase 4)

## Validation Approach

**Phase 3 Validation** (`test_hybrid_retriever.py`):
1. Run same test queries as Phase 2
2. Show individual retriever results + fused ranking
3. Analyze retriever contribution: which retriever "wins" each fused position
4. Verify diversity: if all 15 results come from one retriever, hybrid approach is not adding value

Success criteria:
- Fused results include contributions from both BM25 and vector search
- Documents appearing in both retrievers rank higher (as expected from RRF formula)
- No major query type entirely dominated by one retriever

## Related Work

RRF is well-established in information retrieval:
- **Cormack, Clarke, & Buettcher (2009)**: Original RRF paper, SIGIR
- **Reciprocal Rank Fusion (Wikipedia)**: Accessible overview
- Modern applications: BM25F (field-weighted BM25), learning-to-rank methods that often use RRF as a baseline feature

For this project, we prefer RRF's simplicity and lack of training requirements over more complex fusion methods.

## Next Steps (Phase 4: Reranking)

RRF outputs 15 documents per query. In Phase 4:
1. Pass these 15 fused documents to a cross-encoder reranker
2. Rerank to top-5 for final answer generation
3. Log position changes before/after reranking to understand cross-encoder impact

The combination of RRF (recall-focused) + cross-encoder reranking (precision-focused) provides both breadth and accuracy.
